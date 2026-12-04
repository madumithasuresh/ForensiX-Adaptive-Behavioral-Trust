import asyncio, random, math, sqlite3, threading, os
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import RobustScaler

RES=["repo-main","repo-release","db-orders","db-analytics","object-store","deploy-api","metrics-api","queue-events","config-store","artifact-registry","cache-service","audit-api"]
ACT=["read","write","query","deploy","publish","invoke","list","update"]
TYPES=["service","workload","automation","application","pipeline"]
STATES=["NORMAL","DRIFTING","SUSPICIOUS","HIGH-RISK"]
SCENARIOS=["normal","legitimate_drift","sudden_attack","slow_burn","baseline_poisoning"]
WARMUP=30          # clean observations required before unsupervised models train
FEATS=["novelty","frequency","temporal","sequence","context","accumulated"]
MODEL_FEATS=["novelty","frequency","temporal","sequence","context","accumulated"]

# ---------------------------------------------------------------- storage --
DB_PATH=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"forensix.db")

class DB:
    def __init__(self,path):
        self.lock=threading.Lock()
        self.conn=sqlite3.connect(path,check_same_thread=False)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY AUTOINCREMENT, identity_id TEXT, ts TEXT, step INTEGER,
            scenario TEXT, resource TEXT, action TEXT, state TEXT, risk REAL, drift REAL,
            if_anomaly REAL, attack_label INTEGER, predicted INTEGER, adapted INTEGER, explanation TEXT)""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS transitions(
            id INTEGER PRIMARY KEY AUTOINCREMENT, identity_id TEXT, ts TEXT,
            old_state TEXT, new_state TEXT, risk REAL, reason TEXT)""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS adaptations(
            id INTEGER PRIMARY KEY AUTOINCREMENT, identity_id TEXT, ts TEXT,
            decision TEXT, reason TEXT, adapted INTEGER)""")
        self.conn.commit()

    def insert_event(self,row):
        with self.lock:
            self.conn.execute("""INSERT INTO events(identity_id,ts,step,scenario,resource,action,state,
                risk,drift,if_anomaly,attack_label,predicted,adapted,explanation)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",row)
            self.conn.commit()

    def insert_transition(self,row):
        with self.lock:
            self.conn.execute("""INSERT INTO transitions(identity_id,ts,old_state,new_state,risk,reason)
                VALUES(?,?,?,?,?,?)""",row)
            self.conn.commit()

    def insert_adaptation(self,row):
        with self.lock:
            self.conn.execute("""INSERT INTO adaptations(identity_id,ts,decision,reason,adapted)
                VALUES(?,?,?,?,?)""",row)
            self.conn.commit()

    def recent_adaptations(self,limit=40):
        with self.lock:
            cur=self.conn.execute("SELECT identity_id,ts,decision,reason,adapted FROM adaptations ORDER BY id DESC LIMIT ?",(limit,))
            return [dict(identity_id=r[0],ts=r[1],decision=r[2],reason=r[3],adapted=bool(r[4])) for r in cur.fetchall()]

    def eval_rows(self,limit=4000):
        with self.lock:
            cur=self.conn.execute("SELECT identity_id,step,attack_label,predicted FROM events ORDER BY id DESC LIMIT ?",(limit,))
            return cur.fetchall()

    def wipe(self):
        with self.lock:
            for t in ("events","transitions","adaptations"):
                self.conn.execute(f"DELETE FROM {t}")
            self.conn.commit()

db=DB(DB_PATH)

# --------------------------------------------------------------- profile --
@dataclass
class P:
    iid:str; typ:str
    tr:Counter=field(default_factory=Counter); ta:Counter=field(default_factory=Counter); th:Counter=field(default_factory=Counter)
    cand:Counter=field(default_factory=Counter); risks:deque=field(default_factory=lambda:deque(maxlen=20))
    novs:deque=field(default_factory=lambda:deque(maxlen=20)); events:deque=field(default_factory=lambda:deque(maxlen=35))
    trans:Counter=field(default_factory=Counter); last_key:str=""
    total:int=80; adaptations:int=0; blocked:int=0; cand_events:int=0
    risk:float=7; drift:float=4; trust:float=93; state:str="NORMAL"; last_res:str=""
    explanation:str="Stable behavior matches the identity-specific profile."
    decision:str="Trusted baseline unchanged."; step:int=0
    model:object=None; model_trained:bool=False; feat_buffer:list=field(default_factory=list)
    oc_model:object=None; scaler:object=None; oc_trained:bool=False
    if_anomaly:float=0.0; oc_anomaly:float=0.0; ensemble_anomaly:float=0.0
    cusum:float=0.0; elevated_streak:int=0; candidate_windows:Counter=field(default_factory=Counter)

profiles={}
events=deque(maxlen=100); sockets=set(); scenario="normal"; tick=0; paused=False

def init():
    global profiles
    profiles={}
    for i in range(1,9):
        p=P(f"NHI-{i:02d}",TYPES[(i-1)%len(TYPES)])
        for r in random.sample(RES,3): p.tr[r]=random.randint(15,40)
        for a in random.sample(ACT,2): p.ta[a]=random.randint(15,40)
        for h in [8,9,10,11,14,15,16]: p.th[h]=random.randint(2,9)
        p.last_res=list(p.tr)[0]; profiles[p.iid]=p
    db.wipe()
init()

def clamp(x): return max(0,min(100,float(x)))
def has(c,k): return c.get(k,0)>0

# ------------------------------------------------------------- features ---
def scores(p,e):
    novelty=0 if has(p.tr,e["resource"]) and has(p.ta,e["action"]) else (62 if not has(p.tr,e["resource"]) else 35)
    freq=sum(1 for x in p.events if x["action"]==e["action"])/max(1,len(p.events))
    base=p.ta[e["action"]]/max(1,sum(p.ta.values()))
    frequency=clamp(abs(math.log(max(.05,freq/max(base,.01))))*24) if base else 55
    temporal=5 if p.th[e["hour"]] else 55
    pair=(has(p.tr,e["resource"]) and has(p.ta,e["action"]))
    key=e["resource"]+"|"+e["action"]
    seen_transition = (p.last_key=="" ) or p.trans.get((p.last_key,key),0)>0
    sequence=8 if (pair and seen_transition) else (30 if pair else 60)
    context=(5 if pair else 52)+ (12 if e["frequency"]>=3 else 0)
    if e["resource"] in ["config-store","deploy-api","artifact-registry"] and e["action"] in ["write","update","deploy","publish"]: context+=12
    context=clamp(context)
    accumulated=p.risk
    risk=clamp(.22*novelty+.18*frequency+.15*temporal+.20*sequence+.15*context+.10*accumulated)
    mean=sum(p.novs)/max(1,len(p.novs))
    drift=clamp(.55*mean+.25*frequency+.20*temporal)
    return dict(novelty=round(novelty,1),frequency=round(frequency,1),temporal=round(temporal,1),sequence=round(sequence,1),
                context=round(context,1),accumulated=round(accumulated,1),risk=round(risk,1),drift=round(drift,1),
                _key=key,_pair=pair)

def state(p,s,risk_val):
    """Evidence-based state machine with persistence and hysteresis.
    A single noisy observation is not enough to jump to HIGH-RISK.
    Repeated moderate deviations accumulate through the profile state.
    """
    avg=sum(p.risks)/max(1,len(p.risks))
    elevated=sum(x>=52 for x in p.risks)
    strong=sum(x>=68 for x in p.risks)
    if risk_val>=82 or strong>=4 or (p.elevated_streak>=4 and risk_val>=62):
        return "HIGH-RISK"
    if risk_val>=62 or elevated>=6 or (p.elevated_streak>=4 and s["drift"]>=40):
        return "SUSPICIOUS"
    if s["drift"]>=28 or risk_val>=30 or avg>=30:
        return "DRIFTING"
    return "NORMAL"

def if_vector(s): return [s[k] for k in MODEL_FEATS]

def _anomaly_to_0_100(raw):
    # Robust mapping: IsolationForest/OCSVM decision values are not probabilities.
    return clamp(50 - raw*100)

def apply_hybrid_anomaly(p,s):
    """Hybrid unsupervised detector.
    Isolation Forest + One-Class SVM are trained only from low-risk observations.
    A robust statistical deviation score is blended with both models.
    Candidate/suspicious observations are never added to the training buffer.
    """
    vec=if_vector(s)
    safe_sample=(s["risk"]<30 and s["drift"]<28 and s["novelty"]<35 and s["sequence"]<30)
    if not p.model_trained and safe_sample:
        p.feat_buffer.append(vec)
    if not p.model_trained and len(p.feat_buffer)>=WARMUP:
        try:
            X=p.feat_buffer[-WARMUP:]
            p.scaler=RobustScaler().fit(X)
            Xs=p.scaler.transform(X)
            p.model=IsolationForest(n_estimators=120,contamination=0.08,random_state=42,max_samples="auto")
            p.model.fit(Xs)
            p.oc_model=OneClassSVM(kernel="rbf",gamma="scale",nu=0.08)
            p.oc_model.fit(Xs)
            p.model_trained=True; p.oc_trained=True
        except Exception:
            p.model_trained=False; p.oc_trained=False
    statistical=clamp(.38*s["novelty"]+.22*s["sequence"]+.18*s["temporal"]+.12*s["frequency"]+.10*s["context"])
    if p.model_trained:
        X=p.scaler.transform([vec])
        if_raw=p.model.decision_function(X)[0]
        oc_raw=p.oc_model.decision_function(X)[0]
        p.if_anomaly=_anomaly_to_0_100(if_raw)
        p.oc_anomaly=_anomaly_to_0_100(oc_raw)
        # Agreement of independent detectors is stronger than either alone.
        ml=clamp(.50*p.if_anomaly+.30*p.oc_anomaly+.20*statistical)
        p.ensemble_anomaly=ml
        return ml, clamp(.70*s["risk"]+.30*ml)
    p.ensemble_anomaly=statistical
    return statistical, s["risk"]

# ------------------------------------------------------- event generation --

def event_for(p):
    base_r=random.choice(list(p.tr) or RES[:3]); base_a=random.choice(list(p.ta) or ACT[:2])
    r,a,f,attack=base_r,base_a,1,0
    if scenario=="legitimate_drift":
        target=RES[(int(p.iid[-2:])+3)%len(RES)]
        if p.step>=36 and random.random()<min(.18+(p.step-36)*.025,.72): r,a=target,"read"
    elif scenario=="sudden_attack" and p.step>=40:
        r,a,f=random.choice(["config-store","artifact-registry","deploy-api"]),random.choice(["write","update","publish","deploy"]),random.choice([4,5,6])
        attack=1
    elif scenario=="slow_burn" and p.step>=36:
        target=["object-store","queue-events","audit-api"][int(p.iid[-2:])%3]
        if random.random()<min(.08+(p.step-36)*.018,.70):
            # Gradually changing frequency + action pattern models a slow-burn
            # compromise instead of a one-shot anomaly.
            r=target
            a=random.choice(["read","list","query"]) if p.step<65 else random.choice(["query","list","update"])
            f=1 + min(4,(p.step-36)//10)
            attack=1
    elif scenario=="baseline_poisoning" and p.step>=36:
        # attacker mimics innocuous low-frequency single reads on a new resource,
        # repeated deliberately in an attempt to get it promoted into the trusted baseline
        target=RES[(int(p.iid[-2:])+5)%len(RES)]
        if random.random()<0.85:
            r,a,f=target,"read",1
            attack=1
    return dict(identity_id=p.iid,identity_type=p.typ,timestamp=datetime.now(timezone.utc).isoformat(),
                resource=r,action=a,hour=datetime.now().hour,frequency=f,scenario=scenario,attack_label=attack)

# ----------------------------------------------------------- decision loop --
def process(p,e):
    old=p.state
    s=scores(p,e)
    anomaly, combined_risk = apply_hybrid_anomaly(p,s)
    # Trend signal: slow compromise is characterized by repeated increases
    # in deviation, not merely one anomalous point.
    recent=list(p.risks)[-8:]
    trend=0.0
    if len(recent)>=5:
        first=sum(recent[:3])/3; last=sum(recent[-3:])/3
        trend=clamp((last-first)*2.2)
    s["trend"]=round(trend,1)

    # Benign-looking first-time reads/lists/queries should be treated as
    # candidate drift rather than immediately suspicious. The stronger
    # ensemble/CUSUM evidence can still escalate persistent risky behavior.
    benign_change = (not s["_pair"] and e["action"] in ("read","list","query")
                     and e["frequency"] <= 1 and s["context"] < 65)
    candidate_key=e["resource"]+"|"+e["action"]
    candidate_pressure = p.cand.get(candidate_key,0)
    recent_n=max(1,len(p.events))
    candidate_rate=sum(1 for x in p.events if x.get("resource")==e["resource"] and x.get("action")==e["action"])/recent_n
    # Low-impact novelty is drift-like while it remains intermittent.
    # Very concentrated repetition is treated as a stronger compromise signal.
    if benign_change and candidate_rate < .82:
        combined_risk=min(combined_risk,45.0 if candidate_pressure < 8 else 54.0)
        s["drift"]=min(s["drift"],28.0 if candidate_pressure < 8 else 32.0)

    # CUSUM-like one-sided accumulation captures slow, repeated deviations.
    baseline_allowance=3.0
    excess=max(0.0, combined_risk-48.0-baseline_allowance)
    p.cusum=min(100.0, .86*p.cusum+excess)
    accumulated_bonus=clamp(p.cusum*0.16)
    combined_risk=clamp(combined_risk+accumulated_bonus)

    if benign_change and candidate_pressure >= 8 and candidate_rate >= .82:
        combined_risk=clamp(max(combined_risk,62.0))
    # Strong contextual misuse is escalated even when an identity's historical
    # baseline has not yet accumulated enough evidence.
    sensitive_misuse=(s["context"]>=64 and anomaly>=42)
    if sensitive_misuse:
        combined_risk=max(combined_risk,68.0)
    if s["trend"]>=18 and candidate_pressure>=5 and candidate_rate>=.30:
        combined_risk=max(combined_risk,58.0)
    p.risks.append(combined_risk); p.novs.append(s["novelty"])
    if combined_risk>=52: p.elevated_streak+=1
    else: p.elevated_streak=max(0,p.elevated_streak-1)
    p.risk=.84*p.risk+.16*combined_risk
    p.drift=.84*p.drift+.16*clamp(.55*s["novelty"]+.20*s["frequency"]+.15*s["temporal"]+.10*anomaly)
    p.state=state(p,s,combined_risk)
    # Hysteresis/context guard: intermittent low-impact novelty is explicitly
    # treated as DRIFTING rather than allowing accumulated noise to create a
    # false positive. Persistent concentrated novelty can still escalate.
    if benign_change and candidate_rate < .82 and s["context"] < 64 and anomaly < 60:
        p.state="DRIFTING"
    p.trust=clamp(100-(.75*p.risk+.25*combined_risk))

    unseen=not has(p.tr,e["resource"]) or not has(p.ta,e["action"])
    candidate_key=e["resource"]+"|"+e["action"]
    if unseen or p.state!="NORMAL":
        p.cand[candidate_key]+=1; p.cand_events+=1
    repeated=p.cand[candidate_key]>=4 or sum(p.cand.values())>=7
    stable=sum(x<32 for x in p.risks)>=8
    low=combined_risk<38 and s["context"]<45 and p.cusum<28
    benign_consistency=(not unseen and candidate_rate<.72) or (benign_change and candidate_rate<.72)
    eligible=repeated and stable and low and benign_consistency and p.state in ["NORMAL","DRIFTING"]

    if eligible:
        p.tr[e["resource"]]+=1; p.ta[e["action"]]+=1; p.th[e["hour"]]+=1
        p.adaptations+=1
        if p.last_key: p.trans[(p.last_key,s["_key"])]+=1
        p.decision="✓ Candidate behavior promoted to trusted baseline."
        reason="Repeated + stable + low-risk behavior passed the protected adaptation gate."
    elif unseen or p.state in ["SUSPICIOUS","HIGH-RISK"]:
        p.blocked+=1
        p.decision="⊘ Candidate observed but NOT promoted to trusted baseline."
        reason="Learning blocked: behavior is new or evidence is not sufficiently stable/low-risk."
    else:
        # Only genuinely normal trusted behavior reinforces the baseline.
        if p.state=="NORMAL":
            p.tr[e["resource"]]+=1; p.ta[e["action"]]+=1; p.th[e["hour"]]+=1
            if p.last_key: p.trans[(p.last_key,s["_key"])]+=1
        p.decision="Trusted baseline unchanged." if p.state!="NORMAL" else "Trusted behavior reinforced."
        reason="Trusted baseline reinforced only for normal, profile-consistent behavior." if p.state=="NORMAL" else "Baseline held stable while evidence continues to accumulate."

    p.last_key=s["_key"]; p.last_res=e["resource"]; p.total+=1; p.events.append(e)
    why=f"{old} → {p.state}: risk {combined_risk:.0f}, drift {s['drift']:.0f}. Novelty {s['novelty']:.0f}, sequence {s['sequence']:.0f}, context {s['context']:.0f}, anomaly {anomaly:.0f}."
    p.explanation=why if old!=p.state else ("Stable low-risk change passed the adaptation gate." if eligible else f"Continuous evidence evaluated. Learning gate {'OPEN' if eligible else 'CLOSED'}.")

    # Detection is intentionally conservative: suspicious/high-risk only.
    predicted=1 if p.state in ("SUSPICIOUS","HIGH-RISK") else 0
    db.insert_event((p.iid,e["timestamp"],p.step,scenario,e["resource"],e["action"],p.state,
                      round(combined_risk,1),s["drift"],round(p.ensemble_anomaly,1) if p.model_trained else None,
                      e["attack_label"],predicted,int(eligible),p.explanation))
    db.insert_adaptation((p.iid,e["timestamp"],p.decision,reason,int(eligible)))
    if old!=p.state:
        db.insert_transition((p.iid,e["timestamp"],old,p.state,round(combined_risk,1),why))

    s["risk"]=round(combined_risk,1)
    s["if_anomaly"]=round(p.if_anomaly,1) if p.model_trained else None
    s["ocsvm_anomaly"]=round(p.oc_anomaly,1) if p.oc_trained else None
    s["ensemble_anomaly"]=round(p.ensemble_anomaly,1) if p.model_trained else round(anomaly,1)
    s["trend"]=round(s.get("trend",0),1)
    s.pop("_key",None); s.pop("_pair",None)
    return s,eligible,reason

def pub(p):
    return dict(identity_id=p.iid,identity_type=p.typ,state=p.state,trust_score=round(p.trust,1),risk_score=round(p.risk,1),
                drift_score=round(p.drift,1),total_events=p.total,adaptation_count=p.adaptations,rejected_learning=p.blocked,
                candidate_resources=list(p.cand),trusted_resources=list(p.tr),last_explanation=p.explanation,
                last_decision=p.decision,model_trained=p.model_trained,if_anomaly=round(p.if_anomaly,1) if p.model_trained else None,
                ocsvm_anomaly=round(p.oc_anomaly,1) if p.oc_trained else None,ensemble_anomaly=round(p.ensemble_anomaly,1),
                samples=len(p.feat_buffer))

app=FastAPI(title="ForensiX Adaptive NHI Trust")
@app.on_event("startup")
async def start():
    asyncio.create_task(loop())

async def loop():
    global tick
    while True:
        await asyncio.sleep(.55)
        if paused: continue
        tick+=1
        for p in profiles.values():
            p.step+=1;e=event_for(p);s,ok,reason=process(p,e);e.update(scores=s,state=p.state,adapted=ok,gate_reason=reason,explanation=p.explanation)
            events.appendleft(e)
            for ws in list(sockets):
                try: await ws.send_json({"type":"event","event":e,"profile":pub(p)})
                except: sockets.discard(ws)

@app.get("/")
async def home():
    return HTMLResponse(open("frontend/index.html",encoding="utf8").read())

@app.get("/api/profiles")
async def prof(): return [pub(p) for p in profiles.values()]

@app.get("/api/events")
async def ev(): return list(events)[:60]

@app.get("/api/overview")
async def overview():
    c=Counter(p.state for p in profiles.values())
    return {"identities":len(profiles),"states":{x:c[x] for x in STATES},"events":tick*len(profiles),
            "adaptations":sum(p.adaptations for p in profiles.values()),"blocked":sum(p.blocked for p in profiles.values()),
            "scenario":scenario,"paused":paused}

@app.post("/api/scenario/{s}")
async def set_s(s:str):
    global scenario
    if s not in SCENARIOS: return {"ok":False}
    scenario=s
    for p in profiles.values():
        p.step=0; p.risks.clear(); p.novs.clear(); p.events.clear(); p.cand.clear(); p.cand_events=0; p.trans.clear(); p.last_key=""
        p.risk=7; p.drift=4; p.trust=93; p.state="NORMAL"; p.adaptations=0; p.blocked=0; p.cusum=0; p.elevated_streak=0
        p.model=None; p.model_trained=False; p.oc_model=None; p.oc_trained=False; p.scaler=None; p.feat_buffer=[]; p.if_anomaly=0; p.oc_anomaly=0; p.ensemble_anomaly=0
    return {"ok":True,"scenario":s}

@app.post("/api/pause")
async def pause():
    global paused; paused=True; return {"ok":True,"paused":paused}

@app.post("/api/resume")
async def resume():
    global paused; paused=False; return {"ok":True,"paused":paused}

@app.post("/api/reset")
async def reset(): init();events.clear();return {"ok":True}

@app.get("/api/adaptations")
async def adaptations(): return db.recent_adaptations(40)

@app.get("/api/model")
async def model_status():
    rows=[]
    for p in profiles.values():
        rows.append(dict(identity_id=p.iid,trained=p.model_trained,samples=len(p.feat_buffer),
                          warmup_target=WARMUP,current_anomaly=round(p.ensemble_anomaly,1) if p.model_trained else None))
    return {"algorithm":"Hybrid Unsupervised Ensemble (Isolation Forest + One-Class SVM + Robust Statistical Drift)",
            "isolation_forest_trees":120,"isolation_forest_contamination":0.08,
            "one_class_svm_nu":0.08,"features":FEATS,"warmup_events_per_identity":WARMUP,
            "training_policy":"Only low-risk profile-consistent observations enter the model warm-up; candidate/suspicious behavior is excluded.",
            "identities":rows}

@app.get("/api/evaluation")
async def evaluation():
    rows=db.eval_rows()
    if not rows: return {"status":"insufficient","message":"Insufficient evaluation samples"}
    tp=fp=tn=fn=0
    per_identity_first_attack={}
    per_identity_first_detect={}
    for iid,step,label,pred in rows:
        label=label or 0
        if label==1 and pred==1: tp+=1
        elif label==0 and pred==1: fp+=1
        elif label==0 and pred==0: tn+=1
        elif label==1 and pred==0: fn+=1
        if label==1:
            per_identity_first_attack[iid]=min(per_identity_first_attack.get(iid,step),step)
        if label==1 and pred==1:
            per_identity_first_detect[iid]=min(per_identity_first_detect.get(iid,step),step)
    total=tp+fp+tn+fn
    pos=tp+fn; neg=tn+fp
    if total<40 or pos<5 or neg<5:
        return {"status":"insufficient","message":"Insufficient evaluation samples","counts":{"total":total,"positive":pos,"negative":neg}}
    accuracy=(tp+tn)/total
    precision=tp/(tp+fp) if (tp+fp) else 0
    recall=tp/(tp+fn) if (tp+fn) else 0
    f1=2*precision*recall/(precision+recall) if (precision+recall) else 0
    fpr=fp/(fp+tn) if (fp+tn) else 0
    fnr=fn/(fn+tp) if (fn+tp) else 0
    latencies=[per_identity_first_detect[i]-per_identity_first_attack[i] for i in per_identity_first_attack
               if i in per_identity_first_detect and per_identity_first_detect[i]>=per_identity_first_attack[i]]
    latency=sum(latencies)/len(latencies) if latencies else None
    return {"status":"ok","note":"Synthetic Evaluation — labels and traffic are simulated, not real production data.",
            "accuracy":round(accuracy,3),"precision":round(precision,3),"recall":round(recall,3),"f1":round(f1,3),
            "false_positive_rate":round(fpr,3),"false_negative_rate":round(fnr,3),
            "detection_latency_steps":round(latency,2) if latency is not None else None,
            "counts":{"tp":tp,"fp":fp,"tn":tn,"fn":fn,"total":total}}

@app.websocket("/ws")
async def ws(w:WebSocket):
    await w.accept();sockets.add(w)
    try:
        while True: await w.receive_text()
    except: sockets.discard(w)

app.mount("/static",StaticFiles(directory="frontend"),name="static")
