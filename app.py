# -*- coding: utf-8 -*-
"""Research calculator for two frozen SEER random survival forests.

Run with python -m streamlit run app.py --server.address=127.0.0.1
The app uses no patient workbook. Models are loaded only from checked local bytes.
"""
import gzip
import hashlib
from math import comb
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.ensemble import RandomSurvivalForest

ROOT = Path(__file__).resolve().parent
FILE_HASHES = {
    "OS": "131851aa2f92a48473f2adba6a3f6c8ee314a53e661fbfdf01ea7367d4b53f89",
    "CSS": "b42af47c144649d1d4f2cd469d9fcc4a46827efe2fb607e88d4ace8933248f83",
}
# Each tuple is ONE clinical feature. Its encoded columns always travel together in SHAP.
OS_GROUPS = {
    "age": ("Age",), "race": ("Race_1", "Race_2"),
    "marital": ("Marital.status_1", "Marital.status_2"),
    "grade": ("Grade.recode",), "t": ("T.stage",), "n": ("N.stage",),
    "m": ("M.stage",), "pr": ("PR",), "chemo": ("Chemotherapy",)
}
GROUPS = {"OS": OS_GROUPS, "CSS": {k: OS_GROUPS[k] for k in ("race", "grade", "t", "n", "m")}}
RANGES = {"age": (23, 90), "race": (0, 2), "marital": (0, 2), "grade": (0, 2),
          "t": (1, 4), "n": (0, 3), "m": (0, 1), "pr": (0, 1), "chemo": (0, 1)}
DEMO = {"age": 65, "race": 0, "marital": 0, "grade": 1, "t": 2, "n": 1, "m": 0, "pr": 1, "chemo": 1}


def load_package(endpoint, root=ROOT):
    filename = f"RSF_{endpoint}.pkl.gz"
    model_path = root / filename
    if not model_path.is_file():
        raise FileNotFoundError(f"Place {filename} next to app.py.")
    with gzip.open(model_path, "rb") as stream:
        data = stream.read(40_000_000)
    if hashlib.sha256(data).hexdigest() != FILE_HASHES[endpoint]:
        raise ValueError(f"{endpoint} model checksum mismatch. Restore the original .pkl.gz files next to app.py.")
    package = pickle.loads(data)
    model = package["model"]
    columns = [c for g in GROUPS[endpoint].values() for c in g]
    if (package["package_version"] != "3.0" or package["endpoint"] != endpoint
            or package["model_name"] != "RSF" or not isinstance(model, RandomSurvivalForest)
            or package["scaler"] is not None or list(package["feature_columns"]) != columns
            or list(model.feature_names_in_) != columns or package["evaluation_times_months"] != [36, 60]):
        raise ValueError(f"{endpoint}: unexpected model or column mapping.")
    bg = np.asarray(package["shap_background"], dtype=float)
    if bg.shape != (50, len(columns)) or not np.isfinite(bg).all():
        raise ValueError(f"{endpoint}: invalid SHAP background.")
    if endpoint == "OS" and (tuple(package["input_ranges"]["Age"]) != RANGES["age"]
                            or not package["continuous_transform"]["Age"]["scale"] > 0):
        raise ValueError("OS: invalid age transform.")
    # Avoid parallel reduction jitter and worker proliferation during single-case use.
    model.set_params(n_jobs=1)
    return package


def validate(values, ep):
    for name in GROUPS[ep]:
        val = values.get(name)
        low, high = RANGES[name]
        if (type(val) not in (int, float) or not low <= val <= high or int(val) != val):
            raise ValueError(f"Invalid or missing field: {name}")


def encode(values, package):
    """Map already validated clinical values into the original, ordered feature space."""
    row = {}
    for field, columns in GROUPS[package["endpoint"]].items():
        value = values[field]
        if field == "age":
            tr = package["continuous_transform"]["Age"]
            row["Age"] = (value - tr["center"]) / tr["scale"]
        elif len(columns) == 2:
            row.update({col: float(value == j) for j, col in enumerate(columns, 1)})
        else:
            row[columns[0]] = float(value)
    return [row[col] for col in package["feature_columns"]]


def attribution(package, x, risk):
    """Exact grouped Shapley values of RSF.predict using all 50 stored reference rows."""
    cols = package["feature_columns"]
    groups = GROUPS[package["endpoint"]]
    k = len(groups)
    keys = np.arange(1 << k)
    included = (keys[:, None] & (1 << np.arange(k))) != 0
    mask = np.repeat(included, [len(c) for c in groups.values()], axis=1)
    background = np.asarray(package["shap_background"])
    batch = np.where(mask[:, None, :], np.asarray(x)[None, None, :], background[None, :, :])
    unique, inverse = np.unique(batch.reshape(-1, len(cols)), axis=0, return_inverse=True)
    pred = package["model"].predict(pd.DataFrame(unique, columns=cols))
    vals = pred[inverse.reshape(-1)].reshape(len(keys), len(background)).mean(axis=1)
    size = included.sum(axis=1)
    coeff = np.array([1. / (k * comb(k - 1, i)) for i in range(k)])
    phi = {}
    for i, feature in enumerate(groups):
        absent = keys[~included[:, i]]
        phi[feature] = float(coeff[size[absent]] @ (vals[absent | (1 << i)] - vals[absent]))
    if not np.isclose(vals[0] + sum(phi.values()), risk, atol=1e-8, rtol=1e-10):
        raise ValueError("SHAP additivity check failed.")
    return float(vals[0]), phi


def predict(values, package):
    ep = package["endpoint"]
    validate(values, ep)
    x = encode(values, package)
    df = pd.DataFrame([x], columns=package["feature_columns"], dtype=float)
    model = package["model"]
    risk = float(model.predict(df)[0])
    curve = model.predict_survival_function(df)[0]
    p3, p5 = float(curve(36.0)), float(curve(60.0))
    if not np.isfinite(risk) or not 0 <= p5 <= p3 <= 1:
        raise ValueError("Invalid prediction.")
    base, phi = attribution(package, x, risk)
    cuts = package["risk_score_cutoffs"]
    return {"risk": risk, "p3": p3, "p5": p5, "base": base, "phi": phi,
            "input": dict(zip(package["feature_columns"], x)),
            "cuts": [cuts["lower_to_intermediate"], cuts["intermediate_to_higher"]]}


def calculate(values, mode, models):
    if mode not in ("both", "OS", "CSS"):
        raise ValueError("Unknown endpoint.")
    return {ep: predict(values, models[ep]) for ep in GROUPS if mode in ("both", ep)}


def run_streamlit():
    import streamlit as st
    st.set_page_config(page_title="Male Breast Cancer Survival Calculator", page_icon="🩺",
                       layout="wide", initial_sidebar_state="collapsed")
    st.html("""<style>
    [data-testid=stHeader], [data-testid=stToolbar], #MainMenu, footer {display:none!important}
    .stApp {background:#f4f7fa}
    .block-container {padding:0!important;max-width:none!important}
    [data-testid=stVerticalBlock]{gap:0!important}
    [data-testid=stElementContainer]:has(>div[data-testid=stHtml]){margin:0!important}
    </style>""")

    @st.cache_resource(show_spinner=False)
    def resources():
        models = {ep: load_package(ep) for ep in GROUPS}
        return models, calculate(DEMO, "both", models)

    try:
        models, example = resources()
    except Exception as err:
        st.error(f"模型包加载失败 / Model verification failed. {err}")
        st.stop()

    def process():
        req = st.session_state["mbc_form"]["request"]
        try:
            output = calculate(req["values"], req["mode"], models)
            reply = {"id": req["id"], "result": output}
        except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError):
            reply = {"id": req.get("id") if isinstance(req, dict) else None, "error": True}
        st.session_state["mbc_reply"] = reply

    ui = st.components.v2.component("mbc_rsf", html='<div id="mbc"></div>',
                                    css=STYLE, js=FRONTEND + STREAMLIT_ADAPTER)
    ui(key="mbc_form", width="stretch", height="content",
       data={"demo": DEMO, "example": example, "reply": st.session_state.pop("mbc_reply", None)},
       on_request_change=process)


STREAMLIT_ADAPTER = r"""
export default function(component) {
  const host = component.parentElement.querySelector('#mbc');
  if (!host.calculator) host.calculator = mount(host, component.data.demo, component.data.example);
  host.calculator.send = request => component.setTriggerValue('request', request);
  if (component.data.reply) host.calculator.receive(component.data.reply);
}
"""

STYLE = r"""
:host,#mbc{display:block;width:100%;color-scheme:light}
#mbc{--ink:#172f41;--quiet:#566e80;--line:#dfe7eb;--teal:#087565;--tint:#e8f6f2;--blue:#386acb;--down:#3276c8;--up:#d05c45;background:#f4f7fa;color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei","PingFang SC",Arial,sans-serif;font-variant-numeric:tabular-nums;text-align:left;min-height:100vh;overflow-wrap:anywhere}
#mbc *{box-sizing:border-box}
#mbc h1,#mbc h2,#mbc h3,#mbc p{margin:0;line-height:1.5;letter-spacing:normal;font-family:inherit}
#mbc button,#mbc input,#mbc select{font:inherit;color:inherit}
#mbc button,#mbc select,#mbc summary{cursor:pointer}
#mbc button{border:0;background:none;padding:0;font-weight:550;line-height:1.35}
#mbc button:hover{filter:brightness(.91)}
#mbc button:focus-visible,#mbc summary:focus-visible,#mbc input:focus,#mbc select:focus{outline:3px solid #69c4b45c;outline-offset:1px;border-color:var(--teal)}
#mbc svg{display:inline-block;flex:none;vertical-align:middle}
#mbc .bar,#mbc .between,#mbc .row,#mbc .center,#mbc .chip,#mbc .brand,#mbc .iconbutton{display:flex;align-items:center;gap:9px}
#mbc .between{justify-content:space-between}
#mbc .center,#mbc .iconbutton{justify-content:center}
#mbc .wrap{max-width:1260px;margin:0 auto;padding:0 30px}
#mbc header{background:white;border-bottom:1px solid var(--line)}
#mbc .top{min-height:76px;gap:16px}
#mbc .brand{gap:13px}
#mbc .logo{width:41px;height:41px;border-radius:12px;color:white;background:var(--teal);display:grid;place-items:center}
#mbc h1{font-size:21px;font-weight:720;line-height:1.3;letter-spacing:-.35px}
#mbc .subtitle{margin-top:3px;color:#5b7485;letter-spacing:.3px;font-size:12px}
#mbc .toolset{gap:20px;font-size:13px}
#mbc .iconbutton{gap:6px;color:#425e72;font-size:13px}
#mbc .iconbutton:hover,#mbc summary:hover{color:var(--teal)}
#mbc .chip{display:inline-flex;gap:5px;border-radius:7px;padding:4px 9px;font-size:12px;line-height:1.35;white-space:nowrap;color:var(--teal);background:var(--tint);font-weight:550}
#mbc .notice{gap:14px;min-height:60px;padding:11px 0}
#mbc .notice span.note{font-size:13px;color:var(--quiet)}
#mbc .notice .row{gap:10px}
#mbc .notice .chip{color:#7e5510;background:#fff1ce}
#mbc .notice button{color:var(--teal);font-size:13px;white-space:nowrap}
#mbc .workspace{display:grid;grid-template-columns:minmax(320px, .54fr) 1fr;gap:20px;align-items:start}
#mbc .surface{background:white;border:1px solid var(--line);border-radius:17px;box-shadow:0 2px 5px #153f5505,0 7px 24px #254d6804;min-width:0}
#mbc .form{padding:21px 23px 22px}
#mbc h2{font-size:17px;font-weight:680;letter-spacing:-.2px}
#mbc .tit{gap:8px;display:flex;align-items:center}
#mbc .tit svg{color:var(--teal)}
#mbc .segments{display:flex;background:#f0f4f6;gap:3px;border-radius:10px;padding:4px}
#mbc .segments button{color:var(--quiet);height:32px;flex:1;white-space:nowrap;padding:0 7px;border:1px solid transparent;border-radius:7px;font-size:13px}
#mbc .segments button.active{background:white;box-shadow:0 1px 4px #1c3e5114;color:var(--teal);font-weight:670;border-color:#dce6e8}
#mbc .segments:not(.mode) button{width:58px}
#mbc .mode{margin:18px 0}
#mbc .formgrid{display:grid;grid-template-columns:1fr 1fr;column-gap:14px;row-gap:15px}
#mbc .wide{grid-column:1/-1}
#mbc .field{min-width:0}
#mbc label,#mbc .lab{display:flex;align-items:center;justify-content:space-between;gap:4px;font-size:13px;color:#304b5f;font-weight:590;margin-bottom:6px}
#mbc .lab small,#mbc label small{font-size:11px;font-weight:400;color:#687e8d}
#mbc input,#mbc select,#mbc .pick button{background:#fff;height:40px;border:1px solid #d3dfe5;border-radius:8px;min-width:0;width:100%;font-size:14px}
#mbc input,#mbc select{padding:0 11px;appearance:none}
#mbc input::placeholder,#mbc select:invalid{color:#8394a1}
#mbc .select{position:relative}
#mbc .select svg{position:absolute;right:10px;top:12px;color:#5e7787;pointer-events:none}
#mbc select{padding-right:30px}
#mbc .pick{display:flex;gap:7px}
#mbc .pick button{height:37px;color:#436073;font-size:13px;transition:background .16s,border .16s}
#mbc .pick button:hover,#mbc select:hover,#mbc input:hover{border-color:#85b9b4}
#mbc .pick button.active{color:#006e5d;background:#e7f6f1;border-color:#219783;font-weight:680}
#mbc .line{border-top:1px solid #e8eef2;margin:2px 0 0}
#mbc .primary{width:100%;height:46px;color:white;background:var(--teal);border-radius:9px;margin-top:21px;gap:12px;font-size:15px;font-weight:650}
#mbc .primary:disabled{opacity:.65;cursor:wait}
#mbc .small,#mbc .small p{font-size:12px;color:var(--quiet);line-height:1.65}
#mbc .form .small{margin-top:12px;align-items:start}
#mbc .form .small svg{margin-top:3px}
#mbc .error{margin-top:13px;color:#b44128;font-size:13px}
#mbc .bad input,#mbc .bad select,#mbc .bad .pick button{border-color:#d37561}
#mbc .right{min-width:0;display:grid;gap:18px}
#mbc .cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
#mbc .single{grid-template-columns:1fr}
#mbc .result{--tone:var(--teal);--light:#e3f5ef;--track:#dceeea;padding:19px 21px 16px;position:relative;overflow:hidden}
#mbc .result.css{--tone:var(--blue);--light:#e9f0ff;--track:#e5edf9}
#mbc .result h2{font-size:16px}
#mbc .tag{display:inline-block;font-size:12px;font-weight:740;background:var(--light);color:var(--tone);padding:3px 8px;border-radius:6px}
#mbc .twometrics{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin:18px 0 17px}
#mbc .metric small{font-size:13px;color:var(--quiet);display:block}
#mbc .metric b{display:inline-block;font-size:clamp(22px,2.2vw,32px);color:var(--ink);line-height:1.28;letter-spacing:-1px;font-weight:660;margin:2px 0 9px}
#mbc .metric b small{font-size:.6em;display:inline;color:inherit;margin-left:2px;letter-spacing:0}
#mbc .track{height:6px;background:var(--track);border-radius:6px;overflow:hidden}
#mbc .track i{display:block;background:var(--tone);height:100%;border-radius:inherit}
#mbc .risk{border-top:1px solid #ebeff2;padding-top:13px;flex-wrap:wrap;color:var(--quiet);font-size:13px;gap:6px}
#mbc .risk b{color:var(--ink);margin-left:6px;font-size:15px;font-weight:620}
#mbc .risk .mid{background:#fff1d6;color:#895707}
#mbc .risk .high{background:#fceae7;color:#9c3928}
#mbc .explain{padding:18px 23px 16px}
#mbc .balance{padding:12px 0 10px;flex-wrap:wrap;gap:6px}
#mbc .balance b{color:#344e61;font-weight:640}
#mbc .balance .row{gap:7px}
#mbc .balance .arrow{color:#8c9ba5}
#mbc .dot{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:4px;background:var(--down)}
#mbc .dot.up{background:var(--up)}
#mbc .shapline{display:grid;grid-template-columns:minmax(110px, .66fr) minmax(100px,1fr) 60px;gap:10px;align-items:center;height:31px;font-size:13px}
#mbc .shapline .var{display:flex;gap:7px;min-width:0;align-items:baseline;overflow:hidden;white-space:nowrap}
#mbc .var span{font-size:12px;color:#627786;overflow:hidden;text-overflow:ellipsis}
#mbc .shapline .effect{position:relative;height:100%;background:linear-gradient(90deg,transparent 24.8%,#f2f5f7 25%,transparent 25.2%,transparent 74.8%,#f2f5f7 75%,transparent 75.2%)}
#mbc .effect:before{content:'';position:absolute;left:50%;top:0;height:100%;width:1px;background:#bbcbd4}
#mbc .effect i{position:absolute;top:calc(50% - 5px);height:10px}
#mbc .val{text-align:right;font-weight:590;font-size:13px}
#mbc details{margin-top:12px;border-top:1px solid #e8eef2}
#mbc summary{padding-top:12px;font-size:13px;color:#36556b;font-weight:550}
#mbc .more{padding-top:10px;font-size:13px}
#mbc .more p{margin:8px 0}
#mbc .force{display:flex;height:18px;gap:2px;margin:14px 0 8px;overflow:hidden;border-radius:4px}
#mbc .force i{min-width:0}
#mbc .table{width:100%;border-collapse:collapse;font-size:12px;margin:12px 0 5px}
#mbc .table td,#mbc .table th{padding:5px;text-align:left;border-bottom:1px solid #e9eef2}
#mbc .table td:last-child,#mbc .table th:last-child{text-align:right}
#mbc .hint{display:flex;gap:8px;font-size:12px;color:#617987;align-items:flex-start}
#mbc .hint svg{margin-top:2px}
#mbc .empty{text-align:center;min-height:288px;display:grid;place-items:center;background:#f9fbfc;border:1px dashed #d3dfe4;border-radius:14px;padding:30px}
#mbc .empty svg{color:#83ada8;margin-bottom:10px}
#mbc .empty p{margin:8px auto 0;max-width:330px;font-size:13px;color:var(--quiet)}
#mbc .foot{padding:18px 0 22px;margin-top:15px;gap:10px;font-size:12px;color:#5e7483;border-top:1px solid #dce6eb;flex-wrap:wrap}
#mbc .foot span:last-child{font-size:11px;letter-spacing:.4px}
#mbc dialog{color:var(--ink);background:#fff;border:1px solid var(--line);width:min(550px,93vw);padding:24px 26px;max-height:85vh;border-radius:18px;box-shadow:0 24px 70px #0a27352b}
#mbc dialog::backdrop{background:#122f435c}
#mbc dialog p{font-size:14px;color:#405a6d;margin-top:12px;line-height:1.75}
#mbc dialog .between{border-bottom:1px solid var(--line);padding-bottom:13px}
@media(max-width:1050px){#mbc .wrap{padding:0 18px}#mbc .workspace{gap:14px;grid-template-columns:320px minmax(0,1fr)}#mbc .result,#mbc .form,#mbc .explain{padding:16px}#mbc .cards{gap:11px}#mbc .result h2{font-size:14px}#mbc .shapline{grid-template-columns:minmax(102px,.92fr) 1fr 52px;gap:7px}#mbc .toolset{gap:11px}}
@media(max-width:835px){#mbc .workspace{grid-template-columns:minmax(0,1fr)}#mbc .wrap{max-width:700px}#mbc .toolset .chip{display:none}#mbc .formgrid{row-gap:12px}#mbc .mode{margin:13px 0}#mbc .primary{margin-top:15px}#mbc .notice{min-height:52px}#mbc .metric b{font-size:26px}#mbc .result h2{font-size:15px}}
@media(max-width:560px){#mbc .wrap{padding:0 12px}#mbc .top{min-height:67px;gap:6px}#mbc .brand{gap:8px}#mbc .logo{width:34px;height:34px;border-radius:9px}#mbc h1{font-size:17px}#mbc .subtitle{font-size:10px;letter-spacing:0}#mbc .toolset .hide{display:none}#mbc .toolset button{font-size:12px}#mbc .notice{gap:6px}#mbc .notice span.note{font-size:12px}#mbc .notice .row{gap:6px}#mbc .cards{grid-template-columns:1fr}#mbc .formgrid{column-gap:10px}#mbc .result .twometrics{margin:12px 0}#mbc .metric b{font-size:29px}#mbc .segments:not(.mode) button{width:45px}#mbc .explain{padding:13px}#mbc .shapline{height:36px;grid-template-columns:minmax(96px, .95fr) 1fr 48px;gap:6px}#mbc .shapline .var{flex-direction:column;gap:0;line-height:1.25}#mbc .var span{max-width:100%;font-size:11px}#mbc .right{gap:13px}#mbc .balance{font-size:11px}#mbc label small{display:none}#mbc .foot{font-size:11px}}

#mbc .caution{display:flex;align-items:center;gap:8px;font-size:13px;color:#714d12;background:#fff5dd;border-radius:10px;padding:11px 14px}
#mbc .explain .tag{color:var(--quiet);background:#eef3f6}
@media(min-width:836px) and (max-width:950px){#mbc .twometrics{gap:8px}#mbc .result h2{font-size:13px}#mbc .metric b{font-size:21px}#mbc .result{padding:14px 11px}#mbc .result .between{gap:3px}}
@media(max-width:420px){#mbc .notice .row{flex-wrap:wrap}#mbc .toolset{gap:7px}#mbc .toolset button{gap:3px}#mbc .notice{padding:10px 0}#mbc .top{flex-wrap:wrap}#mbc .shapline .var{align-items:stretch}}
"""

FRONTEND = r"""
function mount(root, demo, example) {
  let en=true, mode="both", active="OS", values={...demo}, results=example, sample=true;
  let seq=0, busy=false, failure=false, pending=0;
  const api={send:null,receive};
  const S=(cn,eng)=>en?eng:cn;
  const paths={
    logo:'<path d="M3 12h5l3-8 3 16 3-8h4"/><path d="M4 7a9.6 9.6 0 0 1 16 0M4 17a9.6 9.6 0 0 0 16 0"/>',
    user:'<circle cx="9" cy="7" r="3.3"/><path d="M2 20v-2c0-6 14-6 14 0v2M16 9h6M19 6v6"/>',
    help:'<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.5v.25"/>',
    lock:'<rect x="5" y="10" width="14" height="11" rx="3"/><path d="M8 10V7a4 4 0 0 1 8 0v3M12 14v3"/>',
    globe:'<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
    reset:'<path d="M4 11a8 8 0 1 1 1 6M4 5v6h6"/>',
    next:'<path d="M4 12h16m-6-6 6 6-6 6"/>',
    down:'<path d="m6 9 6 6 6-6"/>',
    chart:'<path d="M4 3v17h17M8 16v-4m5 4V5m5 11V8"/>',
    close:'<path d="m6 6 12 12M6 18 18 6"/>',
    sample:'<rect x="5" y="5" width="14" height="16" rx="2"/><rect x="9" y="3" width="6" height="4" rx="1" fill="white"/><path d="M9 12h6m-6 4h4"/>'
  };
  const icon=(k,n=17)=>'<svg aria-hidden="true" width="'+n+'" height="'+n+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'+paths[k]+'</svg>';
  const get=sel=>root.querySelector(sel), all=sel=>Array.from(root.querySelectorAll(sel));
  const endpoints=()=>mode==="both"?["OS","CSS"]:[mode];
  const fields=()=>mode==="CSS"?["race","grade","t","n","m"]:["age","race","marital","grade","t","n","m","pr","chemo"];
  function labels(){return {
    age:[S("年龄（岁）","Age (years)")],
    race:[S("种族","Race"),S(["白人","黑人","其他"],["White","Black","Other"])],
    marital:[S("婚姻状态","Marital status"),S(["已婚","单身 / 未婚","曾婚（离异、分居或丧偶）"],["Married","Single / unmarried","Previously married"])],
    grade:[S("组织学分级","Histological grade"),S(["高分化","中分化","低分化"],["Well differentiated","Moderately differentiated","Poorly differentiated"])],
    t:[S("T 分期","T stage"),["T1","T2","T3","T4"]],
    n:[S("N 分期","N stage"),["N0","N1","N2","N3"]],
    m:[S("M 分期","M stage"),["M0","M1"]],
    pr:[S("PR 状态","PR status"),S(["阴性","阳性"],["Negative","Positive"])],
    chemo:[S("化疗","Chemotherapy"),S(["否 / 未知","是"],["No / unknown","Yes"])]
  }}
  const valName=k=>k==="age"?String(values[k]):labels()[k][1][values[k]-(k==="t"?1:0)];
  const fixed=(x,k=2)=>Math.abs(x)<0.5*Math.pow(10,-k)?(0).toFixed(k):x.toFixed(k);
  const signed=x=>(x>=0.005?"+":"")+fixed(x);
  const title=ep=>ep==="OS"?S("总生存率","Overall survival"):S("癌症特异性生存率","Cancer-specific survival");
  function field(k){
    const [lab,opts]=labels()[k], v=values[k], id="field-"+k;
    let html;
    if(k==="age"){
      html='<label for="age">'+lab+'<small>23–90</small></label><input required id="age" data-key="age" type="number" min="23" max="90" step="1" inputmode="numeric" autocomplete="off" placeholder="23–90" value="'+(v??"")+'">';
    }else if(["t","n","m"].includes(k)){
      html='<div id="label-'+k+'" class="lab">'+lab+'</div><div class="pick" role="group" aria-labelledby="label-'+k+'">'+opts.map((opt,i)=>{
        i+=k==="t"?1:0;
        return '<button type="button" data-pick="'+k+'" data-code="'+i+'" aria-pressed="'+(v===i)+'" class="'+(v===i?'active':'')+'">'+opt+'</button>';
      }).join("")+'</div>';
    }else{
      html='<label for="'+k+'">'+lab+'</label><div class="select"><select required data-key="'+k+'" id="'+k+'"><option value="" disabled '+(v==null?'selected':'')+'>'+S("请选择","Select")+'</option>'+opts.map((o,i)=>'<option value="'+i+'" '+(v===i?'selected':'')+'>'+o+'</option>').join("")+'</select>'+icon("down",16)+'</div>';
    }
    return '<div id="'+id+'" class="field '+((mode==="CSS"||!["age","race","pr","chemo"].includes(k))?'wide':'')+'">'+html+'</div>';
  }
  function riskTag(r){
    const idx=r.risk<r.cuts[0]?0:r.risk<r.cuts[1]?1:2;
    return '<span class="chip '+["low","mid","high"][idx]+'">'+S(["较低风险组","中等风险组","较高风险组"],["Lower risk","Intermediate risk","Higher risk"])[idx]+'</span>';
  }
  function card(ep){
    const r=results&&results[ep];
    const metrics=[3,5].map(y=>{
      let width=r?r["p"+y]*100:0;
      return '<div class="metric"><small>'+y+S(" 年生存率","-year survival")+'</small><b>'+(r?width.toFixed(2)+'<small>%</small>':'—')+'</b><div class="track"><i style="width:'+width+'%"></i></div></div>';
    }).join("");
    return '<article class="surface result '+ep.toLowerCase()+'"><div class="between"><h2>'+title(ep)+'</h2><span class="tag">'+ep+'</span></div><div class="twometrics">'+metrics+'</div><div class="between risk"><span>'+S("风险评分","Risk score")+'<b>'+(r?r.risk.toFixed(3):'—')+'</b></span>'+(r?riskTag(r):'')+'</div></article>';
  }
  function explain(){
    if(!results)return '<div class="empty"><div>'+icon("chart",37)+'<h2>'+S("等待计算","Ready to estimate")+'</h2><p>'+S("请确认患者特征后点击计算。这里将展示各项特征对风险评分的贡献。","Check the inputs and calculate to see how each feature contributes to the risk score.")+'</p></div></div>';
    const r=results[active], pairs=Object.entries(r.phi).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));
    const scale=Math.max(...pairs.map(p=>Math.abs(p[1])),1e-10);
    const tabs=mode==="both"?'<div class="segments">'+["OS","CSS"].map(ep=>'<button type="button" data-tab="'+ep+'" aria-pressed="'+(active===ep)+'" class="'+(active===ep?'active':'')+'">'+ep+'</button>').join("")+'</div>':'<span class="tag">'+active+'</span>';
    const rows=pairs.map(([k,x])=>{
      const side=x>0?"left":"right", color=x>0?'var(--up)':'var(--down)';
      return '<div class="shapline" title="'+labels()[k][0]+' · '+valName(k)+' · '+fixed(x,5)+'"><div class="var">'+labels()[k][0]+'<span>'+valName(k)+'</span></div><div class="effect"><i style="background:'+color+';'+side+':50%;width:'+Math.abs(x)/scale*49+'%;border-radius:'+(x>0?'0 4px 4px 0':'4px 0 0 4px')+'"></i></div><div class="val" style="color:'+(Math.abs(x)<.005?'var(--quiet)':x>0?'#b7442e':'#235da2')+'">'+signed(x)+'</div></div>';
    }).join("");
    const forces=[...pairs.filter(p=>p[1]>0),...pairs.filter(p=>p[1]<0).reverse()].map(([k,x])=>
      '<i style="flex:'+Math.abs(x)+';background:'+(x>0?"var(--up)":"var(--down)")+'" title="'+labels()[k][0]+' '+signed(x)+'"></i>').join("");
    return '<div class="surface explain"><div class="between"><h2 class="tit">'+icon('chart',20)+S("特征贡献","Feature contributions")+' <span class="small">SHAP</span></h2>'+tabs+'</div>'+
      '<div class="balance small between"><span class="row">'+S("基线","Baseline")+' <b>'+r.base.toFixed(3)+'</b> '+icon("next",14)+' '+S("评分","Score")+' <b>'+r.risk.toFixed(3)+'</b></span><span><i class="dot"></i>'+S("降低评分","Decreases")+'&nbsp; &nbsp;<i class="dot up"></i>'+S("升高评分","Increases")+'</span></div>'+
      rows+'<details><summary>'+S("查看贡献明细与模型输入","Contributions and encoded inputs")+'</summary><div class="more">'+
      '<p>'+S("下方色带按各项贡献绝对值分段。鼠标悬停可查看特征名称和方向。","Segments show absolute contributions. Hover to see each feature and sign.")+'</p><div class="force">'+forces+'</div><p>'+S("基线","Base")+' '+fixed(r.base,5)+' + ('+fixed(r.risk-r.base,5)+') = '+fixed(r.risk,5)+'</p>'+
      '<p class="small">'+S("使用封包中 50 个背景向量，按临床变量分组完整枚举。数值反映模型如何计算风险评分，不能据此推断治疗效果。","Exact grouped SHAP with the 50 reference vectors in the model package. The contributions explain the model score and do not estimate treatment effects.")+'</p>'+
      '<table class="table"><thead><tr><th>'+S("模型输入列","Encoded feature")+'</th><th>'+S("数值","Value")+'</th></tr></thead><tbody>'+Object.entries(r.input).map(([k,x])=>'<tr><td>'+k+'</td><td>'+(k==="Age"?fixed(x,6):x)+'</td></tr>').join("")+'</tbody></table></div></details></div>';
  }
  function drawResults(){
    get('.right').innerHTML='<div class="cards '+(mode==='both'?'':'single')+'">'+endpoints().map(card).join("")+'</div>'+
      (results&&values.m===1?'<div class="caution">'+icon('help',16)+'<span>'+S("验证集中仅有 17 例 M1 患者，该亚组预测需谨慎解读。","Only 17 validation cases had M1 disease. Interpret this subgroup with caution.")+'</span></div>':'')+explain()+
      '<div class="hint">'+icon('help',15)+'<span>'+S("风险组按各自训练集的评分三分位数划分。两种模型的评分尺度不同，请分别解读。","Groups use training-set risk tertiles. OS and CSS scores have different scales and should be interpreted separately.")+
      (mode==='OS'?'':S(" CSS 将其他死因作为删失。"," CSS censors deaths from other causes."))+'</span></div>';
    all('[data-tab]').forEach(b=>b.onclick=()=>{active=b.dataset.tab;drawResults();get('[data-tab="'+active+'"]').focus({preventScroll:true});});
  }
  function note(){
    get('.notice').innerHTML='<div class="row">'+(sample?'<span class="chip">'+S("虚拟示例","Example")+'</span>':'')+'<span class="note">'+
      (sample?S("当前展示模拟输入。可修改后计算，或清空后重新填写。","Showing a fictional example. Change the inputs or clear the form to begin."):S("预测从确诊日起算的 3 年和 5 年生存率。","Estimates at 3 and 5 years from diagnosis."))+'</span></div>'+
      '<button class="iconbutton" type="button" id="example">'+icon('sample',15)+S("载入示例","Load example")+'</button>';
    get('#example').onclick=()=>{reset(true)};
  }
  function modelInfo(){
    const p=S([
      "基于 SEER 数据库中接受手术的男性乳腺癌患者。训练集 1,330 例，内部验证集 571 例。预测时间从确诊日算起。",
      "两个随机生存森林（RSF）独立估算 3 年及 5 年生存率。OS 包括所有死因，CSS 以乳腺癌相关死亡为事件，其他死因按删失处理。1 − CSS 不能解读为累积死亡发生率。",
      "OS 使用 9 项临床变量，CSS 使用种族、组织学分级及 T、N、M 分期。年龄限 23–90 岁。按研究队列提供的编码填写，请勿猜测缺失值。",
      "风险评分用于比较风险高低，不能当作死亡概率或治疗阈值。风险组依据各自训练集的三分位数划分。SHAP 解释各项特征对评分的贡献。M1 验证样本仅 17 例，该组结果需谨慎解读。",
      "仅供研究，尚未外部验证。结果不能作为诊断、治疗或随访决策依据。输入内容由运行应用的服务器处理，请勿提交身份信息。"
    ],[
      "The SEER cohort includes men with breast cancer treated surgically. Training included 1,330 patients and internal validation included 571. Time starts at diagnosis.",
      "Separate random survival forests estimate 3- and 5-year survival. OS counts deaths from any cause. CSS counts breast cancer deaths and censors other causes. Its complement is not cumulative incidence.",
      "OS uses nine clinical variables. CSS uses race, histological grade and T, N and M stages. The age range is 23–90 years. Use the original study codes. Avoid guessing missing values.",
      "Scores rank risk and are not probabilities or treatment thresholds. Risk groups use training tertiles. SHAP contributions explain the score. Only 17 validation patients had M1 disease. Interpret this subgroup with caution.",
      "Research only. External validation is pending. Do not use these estimates to guide care. The app server processes inputs. Do not enter patient identifiers."
    ]);
    const d=get('dialog');d.innerHTML='<div class="between"><h2>'+S("模型说明","Model details")+'</h2><button aria-label="'+S("关闭","Close")+'">'+icon('close',20)+'</button></div>'+p.map(t=>'<p>'+t+'</p>').join('');
    d.querySelector('button').onclick=()=>d.close();d.showModal();
  }
  function reset(isSample){
    pending=++seq; busy=false;failure=false;sample=isSample;values=isSample?{...demo}:{};
    results=isSample?example:null;render();
  }
  function changed(){
    if(!results&&!busy&&!sample&&!failure)return;
    pending=++seq; results=null; sample=false; busy=false;failure=false;
    note(); drawResults();updateButton();
  }
  function updateButton(){
    const b=get('.primary');b.disabled=busy;
    b.innerHTML=busy?S("正在计算…","Calculating…"):S("计算生存率","Calculate survival")+icon("next",18);
  }
  function validate(){
    let invalid=[];
    const ranges={age:[23,90],race:[0,2],marital:[0,2],grade:[0,2],t:[1,4],n:[0,3],m:[0,1],pr:[0,1],chemo:[0,1]};
    fields().forEach(k=>{
      const v=values[k];
      if(!Number.isInteger(v)||v<ranges[k][0]||v>ranges[k][1]) invalid.push(k);
      get('#field-'+k).classList.toggle('bad',invalid.includes(k));
    });
    if(invalid.length){
      get('.error').textContent=invalid.includes('age')?S("请输入 23–90 岁的整数年龄，并补全标记项。","Enter an integer age from 23 to 90 and complete marked fields."):S("请补全标记的患者特征。","Complete the highlighted fields.");
      get('#field-'+invalid[0]).querySelector('input,select,button').focus();
      return false;
    }
    return true;
  }
  function receive(reply){
    if(!reply||reply.id!==pending||!busy)return;
    busy=false;failure=!!reply.error;updateButton();
    if(failure){get('.error').textContent=S("计算失败，请核对输入和模型文件。","Calculation failed. Check the inputs and model files.");return;}
    results=reply.result;drawResults();
    if(window.innerWidth<836)get('.right').scrollIntoView({behavior:'smooth',block:'start'});
  }
  function render(){
    root.lang=en?"en":"zh-CN";
    root.innerHTML='<header><div class="wrap"><div class="top between"><div class="brand"><div class="logo">'+icon("logo",29)+'</div><div><h1>'+S("男性乳腺癌生存预测","Male Breast Cancer Survival")+'</h1><div class="subtitle">'+S("SEER 研究队列 · 随机生存森林","SEER cohort · Random survival forest")+'</div></div></div>'+
      '<div class="row toolset"><span class="chip">'+icon("lock",14)+S("仅供研究","Research only")+'</span><button class="iconbutton" id="info" aria-label="'+S("模型说明","Model details")+'">'+icon('help')+'<span class="hide">'+S("模型说明","Model details")+'</span></button><button class="iconbutton" id="lang">'+icon('globe')+(en?"中文":"EN")+'</button></div></div></div></header>'+
      '<div class="wrap"><div class="notice between"></div><div class="workspace"><form novalidate autocomplete="off" class="form surface">'+
      '<div class="between"><h2 class="tit">'+icon("user",20)+S("患者特征","Patient details")+'</h2><button class="iconbutton" type="button" id="clear">'+icon("reset",15)+S("清空","Clear")+'</button></div>'+
      '<div class="segments mode">'+["both","OS","CSS"].map(m=>'<button type="button" class="'+(m===mode?'active':'')+'" data-mode="'+m+'" aria-pressed="'+(m===mode)+'">'+(m==='both'?'OS + CSS':S("仅 "+m,m+" only"))+'</button>').join("")+'</div>'+
      '<div class="formgrid">'+fields().map(k=>(k==='t'||k==='pr'?'<div class="line wide"></div>':'')+field(k)).join("")+'</div>'+
      '<div class="error" role="alert"></div><button class="primary center" type="submit"></button>'+
      '<div class="small row">'+icon("lock",14)+'<span>'+S("数据由应用服务器处理，请勿提交身份信息。","Inputs are processed on the app server. Do not enter identifiers.")+'</span></div></form>'+
      '<section class="right" aria-live="polite"></section></div>'+
      '<div class="between foot"><span>'+S("仅供研究 · 已完成内部验证，尚未外部验证。请勿用于临床决策。","Research only · Internally validated. External validation pending. Do not use for clinical decisions.")+'</span><span>SEER &nbsp; / &nbsp; RSF &nbsp; · &nbsp; 36 & 60 '+S("个月（自确诊起）","months from diagnosis")+'</span></div></div><dialog></dialog>';
    note(); drawResults();updateButton();
    get('#info').onclick=modelInfo;
    get('#lang').onclick=()=>{en=!en;render()};
    get('#clear').onclick=()=>{reset(false);get('.formgrid input,.formgrid select').focus()};
    all('[data-mode]').forEach(b=>b.onclick=()=>{
      if(mode===b.dataset.mode)return;
      mode=b.dataset.mode;active=mode==="CSS"?"CSS":"OS";pending=++seq;busy=false;
      results=sample?example:null;render();
    });
    function update(k,v){
      values[k]=v;
      get('#field-'+k).classList.remove("bad");get('.error').textContent="";
      changed()
    }
    all('[data-key]').forEach(c=>c.oninput=()=>update(c.dataset.key,c.value===""?null:Number(c.value)));
    all('[data-pick]').forEach(b=>b.onclick=()=>{
      const k=b.dataset.pick;update(k,Number(b.dataset.code));
      all('[data-pick="'+k+'"]').forEach(q=>{q.classList.toggle("active",b===q);q.setAttribute("aria-pressed",String(b===q))});
    });
    get('form').onsubmit=ev=>{
      ev.preventDefault();
      if(busy||!validate())return;
      get('.error').textContent='';pending=++seq;busy=true;updateButton();
      api.send({id:pending,mode,values:Object.fromEntries(fields().map(k=>[k,values[k]]))});
    };
  }
  render();return api;
}
"""

if __name__ == "__main__":
    run_streamlit()
