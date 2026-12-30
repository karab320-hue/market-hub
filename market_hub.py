import time,sqlite3
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,requests,streamlit as st,plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from zoneinfo import ZoneInfo


from urllib.parse import quote
import threading
from html import escape
ET=ZoneInfo('America/New_York')
Q=pd.Timedelta(minutes=15)
DB=Path(__file__).with_name('market_hub.sqlite')
GROUPS={
'Crypto':{c:(c if c!='HYPE' else 'HYPE32196')+'-USD' for c in ['BTC','SOL','ETH','XRP','DOGE','ZEC','NEAR','HYPE']},
'Metals':{'Gold':'GC=F','Silver':'SI=F','Copper':'HG=F','Platinum':'PL=F','Palladium':'PA=F'},
'Energy':{'WTI Crude Oil':'CL=F','Natural Gas':'NG=F','Brent Crude Oil':'BZ=F'},
'Treasuries':{'2-year note':'ZT=F','5-year note':'ZF=F','10-year note':'ZN=F','Long bond (20Y proxy)':'ZB=F'},
'Forex':{'AUD/USD':'AUDUSD=X','USD/MXN':'MXN=X','USD/CAD':'USDCAD=X','GBP/USD':'GBPUSD=X','EUR/USD':'EURUSD=X','USD/JPY':'JPY=X'}}
SYMS={n:s for items in GROUPS.values() for n,s in items.items()}
TYPE={n:g for g,items in GROUPS.items() for n in items}
def label(t):return t.tz_convert(ET).strftime('%b %d · %I:%M %p')
def number(n,v):
    digits=6 if TYPE[n]=='Treasuries' or v<1 else 5 if TYPE[n]=='Forex' and n!='USD/JPY' else 4 if v<10 else 3 if v<200 else 2
    return f'{v:,.{digits}f}'
def fetch(n,span,mins=5):
    sym=SYMS[n]
    r=requests.get('https://query1.finance.yahoo.com/v8/finance/chart/'+quote(sym,safe=''),params={'interval':str(mins)+'m','range':span},headers={'User-Agent':'Mozilla/5.0'},timeout=15)
    r.raise_for_status()
    a=r.json()['chart']['result'][0]
    m=a['meta']
    if n=='USD/CAD' and m.get('shortName')=='USD/CAD' and m.get('symbol')=='CAD=X':sym='CAD=X'
    if m['symbol']!=sym or m['dataGranularity']!=str(mins)+'m':raise ValueError(str((sym,m['symbol'],m['dataGranularity'])))
    if TYPE[n]=='Forex' and m['currency']!=n[-3:]:raise ValueError('Quote mismatch')
    d=pd.DataFrame(a['indicators']['quote'][0],index=pd.to_datetime(a['timestamp'],unit='s',utc=True)).iloc[:-1].copy()
    d=d[d.index==d.index.floor(f'{mins}min')].sort_index()
    d.index+=pd.Timedelta(minutes=mins)
    if 'volume' not in d:d['volume']=0.
    d=d[~d.index.duplicated(keep='last')].dropna(subset=['open','high','low','close'])
    d=d[(d.close>0)&(d.high>=d.low)]
    if d.empty:raise ValueError('No quotes')
    return d
@st.cache_resource
def pool():
    return ThreadPoolExecutor(8),{},threading.Lock()
def poll(n,span,mins,ttl):
    executor,jobs,lock=pool()
    key=(n,span,mins)
    with lock:
        state=jobs.setdefault(key,dict(next=0,d=None,error=''))
        job=state.get('job')
        if job and job.done():
            try:state.update(d=job.result(),error='')
            except Exception as ex:state.update(error=type(ex).__name__,next=time.time()+90)
            state['job']=None
        if state['next']<=time.time() and not state.get('job'):
            state.update(job=executor.submit(fetch,n,span,mins),next=time.time()+ttl)
        return state['d'],state['error']
def feed(n,now):
    short,err=poll(n,'5d',5,150)
    long,err2=poll(n,'60d',5,14400)
    parts=[d for d in (long,short) if d is not None]
    if err or (short is not None and open_at(n,now) and short.index[-1]<now-Q):
        one,_=poll(n,'5d',1,150)
        if one is not None:
            groups=one.resample('5min',label='right',closed='right')
            agg=groups.agg(dict(open='first',close='last',low='min',high='max',volume='sum'))
            complete=agg.loc[groups.size().eq(5)]
            if len(complete):parts.append(complete)
    if not parts:return None,err or err2 or 'Loading quotes…'
    cutoff=now-pd.Timedelta(minutes=1 if TYPE[n] in ('Crypto','Forex') else 10)
    d=pd.concat(parts)
    d=d[~d.index.duplicated(keep='last')].sort_index().loc[:cutoff]
    if d.empty:return None,'No completed candles'
    return d,'' if long is not None else 'History unavailable' if err2 else 'Loading history…'
def fx_indicators(d):
    c=d.close
    change=c.diff()
    f=pd.DataFrame(index=c.index)
    for n in (1,3,6,12):
        f['r'+str(n)]=c.pct_change(n,fill_method=None)
    for n in (5,9,20):
        f['ema'+str(n)]=c/c.ewm(span=n,adjust=False).mean()-1
    f['risk']=f.r1.rolling(12).std()
    f['rsi']=100*change.clip(lower=0).rolling(14).sum()/change.abs().rolling(14).sum().replace(0,np.nan)
    f['rsi']=f.rsi.fillna(50)
    f['momentum']=c.pct_change(4,fill_method=None)
    f['range']=(d.high-d.low)/c
    return f.replace([np.inf,-np.inf],np.nan)

def fx_quarters(d):
    # Require the actual boundary candle, not a stale earlier quote.
    q=d.resample('15min',label='right',closed='right').agg(
        dict(open='first',high='max',low='min',close='last'))
    q['close']=d.close.reindex(q.index)
    return q

def fx_fit(d,t):
    bars=fx_quarters(d.loc[:t-Q])
    f=fx_indicators(bars)
    c=bars.close
    # Features ending at s predict close(s+30) > close(s+15).
    valid=c.notna().rolling(13).sum().eq(13)
    x=f[valid & c.shift(-1).notna() & c.shift(-2).notna()].dropna()
    y=np.sign(c.shift(-2)-c.shift(-1)).loc[x.index].astype(int)
    if len(y)<180: raise ValueError('Need more trading history')
    if t-Q not in f.index or not valid.get(t-Q,False) or f.loc[t-Q].isna().any():
        raise ValueError('Waiting for 13 consecutive quarters after a gap')
    a,b=int(len(y)*.6),int(len(y)*.8)
    scores=[]; predictions=[]
    for title,cols in [('Standard',['r1','r3','r6','r12','risk','rsi','momentum']),('Trend',list(f.columns))]:
        z=x[cols]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300))
        model.fit(z.iloc[:a-2],y.iloc[:a-2])
        if len(model.classes_)!=3 or y.iloc[a:b-2].nunique()!=3:
            raise ValueError('Need all three directions in fit and calibration data')
        def raw(u): return model.decision_function(u)
        cal=LogisticRegression(max_iter=300).fit(raw(z.iloc[a:b-2]),y.iloc[a:b-2])
        p=cal.predict_proba(raw(z.iloc[b:]))
        down,flat,up=cal.predict_proba(raw(f.loc[[t-Q],cols]))[0]
        predictions.extend([float(up),float(down)])
        target=y.iloc[b:].to_numpy()
        scores.append(dict(Model=title,Fit=a-2,Calibration=b-a-2,Test=len(p),
            Accuracy=round(float(np.mean((p.argmax(axis=1)-1)==target)),4),
            Majority=round(float(np.mean(target==y.iloc[:a-2].mode().iloc[0])),4),
            Flat_rate=round(float(np.mean(target==0)),4),
            Brier=round(float(np.mean(((p-np.eye(3)[target+1])**2).sum(axis=1))),4)))
    return predictions,scores

def bond_indicators(d):
    c=d.close
    change=c.diff()
    v=d.volume.fillna(0)
    f=pd.DataFrame(index=c.index)
    for n in (1,3,6,12):
        f['r'+str(n)]=c.pct_change(n,fill_method=None)
    for n in (5,9,20):
        f['ema'+str(n)]=c/c.ewm(span=n,adjust=False).mean()-1
    f['risk']=f.r1.rolling(12).std()
    f['rsi']=100*change.clip(lower=0).rolling(14).sum()/change.abs().rolling(14).sum().replace(0,np.nan)
    f['rsi']=f.rsi.fillna(50)
    f['volume']=(v/v.rolling(20).mean().replace(0,np.nan)).fillna(0)
    f['vwap']=c/((v*c).rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan))-1
    f['vwap']=f.vwap.fillna(0)
    f['range']=(d.high-d.low)/c
    return f.replace([np.inf,-np.inf],np.nan)

def bond_quarters(d):
    # Last printed close within the quarter. Missing quarters stay missing.
    return d.resample('15min',label='right',closed='right').agg(
        dict(open='first',high='max',low='min',close='last',volume='sum'))

def bond_fit(d,t):
    bars=bond_quarters(d.loc[:t-Q])
    f=bond_indicators(bars)
    c=bars.close
    # Features ending at s predict close(s+30) > close(s+15).
    valid=c.notna().rolling(13).sum().eq(13)
    x=f[valid & c.shift(-1).notna() & c.shift(-2).notna()].dropna()
    y=np.sign(c.shift(-2)-c.shift(-1)).loc[x.index].astype(int)
    if len(y)<180: raise ValueError('Need more trading history')
    if t-Q not in f.index or not valid.get(t-Q,False) or f.loc[t-Q].isna().any():
        raise ValueError('Waiting for 13 consecutive quarters after a gap')
    a,b=int(len(y)*.6),int(len(y)*.8)
    scores=[]; predictions=[]
    for title,cols in [('Standard',['r1','r3','r6','r12','risk','rsi','volume']),('Trend',list(f.columns))]:
        z=x[cols]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300))
        model.fit(z.iloc[:a-2],y.iloc[:a-2])
        if len(model.classes_)!=3 or y.iloc[a:b-2].nunique()!=3:
            raise ValueError('Need all three directions in fit and calibration data')
        def raw(u): return model.decision_function(u)
        cal=LogisticRegression(max_iter=300).fit(raw(z.iloc[a:b-2]),y.iloc[a:b-2])
        p=cal.predict_proba(raw(z.iloc[b:]))
        down,flat,up=cal.predict_proba(raw(f.loc[[t-Q],cols]))[0]
        predictions.extend([float(up),float(down)])
        target=y.iloc[b:].to_numpy()
        scores.append(dict(Model=title,Fit=a-2,Calibration=b-a-2,Test=len(p),
            Accuracy=round(float(np.mean((p.argmax(axis=1)-1)==target)),4),
            Majority=round(float(np.mean(target==y.iloc[:a-2].mode().iloc[0])),4),
            Flat_rate=round(float(np.mean(target==0)),4),
            Brier=round(float(np.mean(((p-np.eye(3)[target+1])**2).sum(axis=1))),4)))
    return predictions,scores

def binary_indicators(d):
    c=d.close
    change=c.diff()
    v=d.volume.fillna(0)
    f=pd.DataFrame(index=c.index)
    for n in (1,3,6,12):
        f['r'+str(n)]=c.pct_change(n,fill_method=None)
    for n in (5,9,20):
        f['ema'+str(n)]=c/c.ewm(span=n,adjust=False).mean()-1
    f['risk']=f.r1.rolling(12).std()
    f['rsi']=100*change.clip(lower=0).rolling(14).sum()/change.abs().rolling(14).sum().replace(0,np.nan)
    f['rsi']=f.rsi.fillna(50)
    f['volume']=(v/v.rolling(20).mean().replace(0,np.nan)).fillna(0)
    f['vwap']=c/((v*c).rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan))-1
    f['vwap']=f.vwap.fillna(0)
    f['range']=(d.high-d.low)/c
    return f.replace([np.inf,-np.inf],np.nan)

def binary_quarters(d):
    # Last printed close within the quarter. Missing quarters stay missing.
    return d.resample('15min',label='right',closed='right').agg(
        dict(open='first',high='max',low='min',close='last',volume='sum'))

def binary_fit(d,t,crypto=False):
    bars=binary_quarters(d.loc[:t-Q])
    f=fx_indicators(bars) if crypto else binary_indicators(bars)
    c=bars.close
    # Features ending at s predict close(s+30) > close(s+15).
    valid=c.notna().rolling(13).sum().eq(13)
    x=f[valid & c.shift(-1).notna() & c.shift(-2).notna()].dropna()
    y=(c.shift(-2)>c.shift(-1)).loc[x.index].astype(int)
    if len(y)<180: raise ValueError('Need more trading history')
    if t-Q not in f.index or not valid.get(t-Q,False) or f.loc[t-Q].isna().any():
        raise ValueError('Waiting for 13 consecutive quarters after a gap')
    a,b=int(len(y)*.6),int(len(y)*.8)
    scores=[]; predictions=[]
    for title,cols in [('Standard',['r1','r3','r6','r12','risk','rsi','momentum' if crypto else 'volume']),('Trend',list(f.columns))]:
        z=x[cols]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300))
        model.fit(z.iloc[:a-2],y.iloc[:a-2])
        def raw(u): return model.decision_function(u).reshape(-1,1)
        cal=LogisticRegression().fit(raw(z.iloc[a:b-2]),y.iloc[a:b-2])
        p=cal.predict_proba(raw(z.iloc[b:]))[:,1]
        predictions.append(float(cal.predict_proba(raw(f.loc[[t-Q],cols]))[0,1]))
        target=y.iloc[b:].to_numpy()
        scores.append(dict(Model=title,Fit=a-2,Calibration=b-a-2,Test=len(p),
            Accuracy=round(float(np.mean((p>=.5)==target)),4),
            Majority=round(float(np.mean(target==int(y.iloc[:a-2].mean()>=.5))),4),
            Brier=round(float(np.mean((p-target)**2)),4)))
    return predictions,scores


def open_at(n,t):
    if TYPE[n]=='Crypto':return True
    e=t.tz_convert(ET)
    fx=TYPE[n]=='Forex'
    return e.weekday()!=5 and not (e.weekday()==6 and e.hour<(17 if fx else 18) or e.weekday()==4 and e.hour>=17 or not fx and e.hour==17)

@st.cache_data(max_entries=100,show_spinner=False)
def estimate(n,t,_d):
    if TYPE[n]=='Forex':return fx_fit(_d,t)
    if TYPE[n]=='Treasuries':return bond_fit(_d,t)
    return binary_fit(_d,t,TYPE[n]=='Crypto')

def journal(db,n,d,t):
    start=int(t.timestamp())
    rows=db.execute('select start from calls where name=? and outcome is null and start<?',(n,start)).fetchall()
    if rows:
        c=fx_quarters(d).close if TYPE[n]=='Forex' else binary_quarters(d).close
        for s, in rows:
            a=pd.Timestamp(s,unit='s',tz='UTC')
            if a+Q>d.index[-1]:continue
            ref,end=c.get(a),c.get(a+Q)
            if pd.notna(ref) and pd.notna(end):
                db.execute('update calls set ref=?,finish=?,outcome=? where name=? and start=?',(float(ref),float(end),int(np.sign(end-ref)),n,s))
    def current():
        return db.execute('select up,down,flat,late from calls where name=? and start=?',(n,start)).fetchone()
    old=current()
    if old:return old,''
    if not open_at(n,t):return None,'Scheduled break'
    if d.index[-1]<t-Q or t-Q not in d.index:return None,'Awaiting boundary data'
    p,_=estimate(n,t,d)
    up=p[0]; down=p[1] if len(p)==4 else 1-up
    stamp=int(time.time())
    if start<=stamp<start+900:
        db.execute('insert or ignore into calls(name,start,recorded,up,down,flat,late) values(?,?,?,?,?,?,?)',(n,start,stamp,up,down,max(0.,1-up-down) if len(p)==4 else None,int(stamp>=start+60)))
    return current(),''

def svg(d):
    k=d.tail(36)
    lines=[d.close.ewm(span=i,adjust=False).mean().tail(len(k)) for i in [5,9,20]]
    lo=min(k.low.min(),*(z.min() for z in lines))
    hi=max(k.high.max(),*(z.max() for z in lines))
    def y(x):return 8+84*(hi-x)/max(hi-lo,1e-10)
    out=['<svg viewBox="0 0 360 100" width="100%" role="img" aria-label="Five minute candles with three moving averages">']
    for h in [20,50,80]:out.append(f'<path d="M0 {h} H360" stroke="#263951"/>')
    for j,r in enumerate(k.itertuples()):
        color='#40d3a2' if r.close>=r.open else '#ff7a80'
        x=10*j+5
        out.append(f'<path d="M{x} {y(r.high):.1f} V{y(r.low):.1f}" stroke="{color}"/><rect x="{x-3}" y="{min(y(r.open),y(r.close)):.1f}" width="6" height="{max(1,abs(y(r.open)-y(r.close))):.1f}" fill="{color}"/>')
    for z,color in zip(lines,['#6fea69','#ffca52','#67acff']):
        path=' '.join(f'{10*j+5},{y(v):.1f}' for j,v in enumerate(z))
        out.append(f'<polyline points="{path}" stroke="{color}" fill="none" stroke-width="1.35"/>')
    return ''.join(out)+'</svg>'

def card(n,d,rec,msg):
    last='—'; stamp=''; graph='<div style="height:90px"></div>'
    if d is not None:
        last=number(n,d.close.iloc[-1]);stamp=label(d.index[-1])+' ET';graph=svg(d)
    if rec:
        u,v,f,late=rec
        side,color=('UP','#54ddac') if u>=.55 else ('DOWN','#ff898f') if v>=.55 else ('NO TRADE','#a7b9ce')
        more=f' · FLAT {f:.1%}' if f is not None else ''
        dn='DOWN' if f is not None else 'DOWN/FLAT'
        msg=f'<span style="color:#54ddac">UP {u:.1%}</span> · <span style="color:#ff898f">{dn} {v:.1%}</span>{more}'
        if late:side+=' · LATE'
    else:side,color='WAIT','#a7b9ce';msg=escape(msg)
    return f"""<section style="min-width:0;padding:15px;background:#101f33;color:#f1f6fc;border:1px solid #263951;border-radius:14px">
    <div style="display:flex;justify-content:space-between;gap:4px;align-items:center"><strong>{n}</strong><small style="font-size:11px;color:{color};font-weight:700">{side}</small></div>
    <div style="font-size:23px;font-weight:600;font-variant-numeric:tabular-nums">{last}</div>
    <div style="font-size:12px;color:#acc1d8">{SYMS[n]} · {stamp}</div>{graph}<div style="font-size:12px;color:#d3deeb">{msg}</div></section>"""

@st.fragment(run_every=1)
def countdown():
    s=900-int(time.time())%900
    st.metric('Next interval',f'{s//60:02}:{s%60:02}')

def detail(n,d,minute):
    if minute:
        one,err=poll(n,'5d',1,120)
        if one is not None and one.index[-1]>=d.index[-1]-pd.Timedelta(minutes=5):
            d=one.loc[:pd.Timestamp.now(tz='UTC')-pd.Timedelta(minutes=1)]
        else:
            st.caption('Showing 5-minute candles until minute data is available.')
            minute=False
    k=d.tail(100); x=k.index.tz_convert(ET).strftime('%m/%d %H:%M')
    fig=go.Figure(go.Candlestick(x=x,open=k.open,high=k.high,low=k.low,close=k.close,name=n))
    for i,c in [(5,'#16a34a'),(9,'#eab308'),(20,'#2563eb')]:
        fig.add_scatter(x=x,y=d.close.ewm(span=i,adjust=False).mean().tail(100),name=f'EMA {i}',line=dict(color=c,width=1.5))
    fig.update_layout(height=385,margin=dict(t=10,r=8,b=5,l=5),xaxis_rangeslider_visible=False,legend_orientation='h',uirevision=n+str(minute))
    fig.update_xaxes(type='category',nticks=6)
    st.caption(f'{n}  /  {1 if minute else 5} min  /  {label(d.index[-1])} ET  /  RSI {fx_indicators(d.tail(100)).rsi.iloc[-1]:.1f}')
    st.plotly_chart(fig,width='stretch')

@st.fragment(run_every=12)
def board(groups,focus,minute):
    now=pd.Timestamp.now(tz='UTC'); t=now.floor('15min')
    st.markdown(f"**{label(t)} – {(t+Q).tz_convert(ET):%I:%M %p} ET**  ·  Frozen forecasts  ·  5-minute charts")
    st.caption('EMA 5 green  /  9 yellow  /  20 blue   •   Late entries are excluded from accuracy. Each card shows its last bar time.')
    results={}; notes=[]; detail_data=None
    with sqlite3.connect(DB,timeout=15) as db,threadpool_limits(1):
        db.execute('create table if not exists calls(name text,start integer,recorded integer,up real,down real,flat real,late integer,ref real,finish real,outcome integer,primary key(name,start))')
        for n in SYMS:
            rec=None;d=None;msg=''
            try:
                d,msg=feed(n,now)
                if d is not None:
                    if n==focus:detail_data=d
                    if not msg:rec,msg=journal(db,n,d,t)
            except Exception as exc:
                msg='Insufficient data' if isinstance(exc,ValueError) else 'Feed or model unavailable'
                notes.append(n+' · '+str(exc)[:130])
            results[n]=card(n,d,rec,msg)
        log=pd.read_sql_query('select * from calls order by start desc',db)
    if focus!='Overview only':
        if detail_data is not None:detail(focus,detail_data,minute)
        else:st.caption('Waiting for '+focus)
    for group in groups:
        st.subheader(group)
        if group=='Treasuries':st.caption('Futures prices, not yields. ZB is a broad long-bond proxy, not a dedicated 20-year quote.')
        if group=='Forex':st.caption('UP means one unit of the first currency buys more of the second.')
        if group=='Crypto':st.caption('USD research model • different from the standalone crypto bot.')
        st.html('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,285px),1fr));gap:12px">'+''.join(results[n] for n in GROUPS[group])+'</div>')
    with st.expander('Forward results and CSV export'):
        done=log.loc[(log.late==0)&log.outcome.notna()].copy()
        if len(done):
            pred=done[['down','flat','up']].fillna(-1).to_numpy().argmax(axis=1)-1
            done['correct']=pred==np.where(done.flat.isna()&(done.outcome==0),-1,done.outcome)
            st.dataframe(done.groupby('name').correct.agg(['count','mean']).rename(columns={'mean':'Accuracy'}))
        else:st.caption('Waiting for completed on-time intervals.')
        for col in ['start','recorded']:log[col]=pd.to_datetime(log[col],unit='s',utc=True).dt.tz_convert(ET)
        st.download_button('Export all forecasts',log.to_csv(index=False),'all_markets.csv')
        st.dataframe(log.head(26),hide_index=True)
    if notes:
        with st.expander('Data notices'):st.write(notes)

def score(log,now):
    d=log.loc[(log.late==0)&log.outcome.notna()&(log.start+900<=now)&
              ((log.recorded-log.start).between(0,59))].copy().sort_values('start')
    p=d[['down','flat','up']].fillna(-1).to_numpy(dtype=float)
    d['confidence']=p.max(axis=1)
    d['signal']=d[['down','up']].max(axis=1)>=.55
    d['actual']=np.where(d.flat.isna()&(d.outcome==0),-1,d.outcome).astype(int)
    d['hit']=(p.argmax(axis=1)-1)==d.actual
    d['brier']=((np.maximum(p,0)-np.eye(3)[d.actual.to_numpy()+1])**2).sum(axis=1)
    ts=pd.to_datetime(d.start,unit='s',utc=True).dt.tz_convert(ET)
    d['day']=ts.dt.date
    d['hour']=ts.dt.strftime('%H:00')
    d['band']=pd.cut(d.confidence,[0,.4,.45,.5,.55,.6,.65,.7,.8,1.01],right=False,
       labels=['Under 40%','40–<45%','45–<50%','50–<55%','55–<60%','60–<65%','65–<70%','70–<80%','80–100%'])
    return d

def summary(d):
    freq=d.actual.value_counts(normalize=True)
    return {'Count':len(d),'Accuracy %':round(d.hit.mean()*100,2),
            'Avg confidence %':round(100*d.confidence.mean(),2),'Brier':round(d.brier.mean(),4),
            'Best constant %':round(freq.max()*100,2),'Lead (pp)':round(100*(d.hit.mean()-freq.max()),2)}

def evidence(d):
    if len(d)<200 or d.day.nunique()<14:return 'Collecting data'
    x=pd.DataFrame({'hits':d.hit.astype(int),'count':1,**{str(i):(d.actual==i).astype(int) for i in [-1,0,1]}})
    arr=x.groupby(d.day).sum().to_numpy()
    draws=np.random.default_rng(11).integers(0,len(arr),(2000,len(arr)))
    v=arr[draws].sum(axis=1)
    lo,hi=np.quantile(100*(v[:,0]-v[:,2:].max(axis=1))/v[:,1],[.025,.975])
    return f'{lo:+.1f} to {hi:+.1f} pp'

def runs(d):
    a=d.sort_values('start').hit
    groups=a.ne(a.shift()).cumsum()
    r=a.groupby(groups).agg(['first','size'])
    def longest(v):return int(r.loc[r['first']==v,'size'].max()) if (r['first']==v).any() else 0
    return {'Current':('W' if a.iloc[-1] else 'L')+str(int(r.iloc[-1]['size'])),
            'Longest W':longest(True),'Longest L':longest(False)}

def merge_archive(log,file):
    a=pd.read_csv(file)[log.columns].copy()
    for c in ['start','recorded']:
        a[c]=pd.to_datetime(a[c],utc=True,format='mixed').map(lambda t:int(t.timestamp()))
    for c in ['late','up','down','flat','outcome','ref','finish']:a[c]=pd.to_numeric(a[c])
    if not (a.name.isin(SYMS)&a.late.isin([0,1])&a.outcome.fillna(0).isin([-1,0,1])&
            a.start.mod(900).eq(0)&a.up.between(0,1)&a.down.between(0,1)&a.flat.fillna(0).between(0,1)&
            a.flat.notna().eq(a.name.map(TYPE).isin(['Forex','Treasuries']))&
            ((a.up+a.down+a.flat.fillna(0)-1).abs()<.00001)).all():raise ValueError()
    return pd.concat([log,a],ignore_index=True).drop_duplicates(['name','start'],keep='first')

@st.fragment(run_every=60)
def accuracy():
    st.subheader('Forward accuracy')
    st.caption('Updates every minute while open. Only resolved forecasts recorded within the first 60 seconds are scored.')
    with sqlite3.connect(DB,timeout=10) as db:
        if not db.execute("select 1 from sqlite_master where name='calls'").fetchone():
            st.info('Open Charts once to initialize the journal.');return
        log=pd.read_sql_query('select * from calls',db)
    with st.expander('Include a previous Market Hub CSV'):
        upload=st.file_uploader('Original all_markets.csv or PRO export',type='csv')
        st.caption('Session only. Existing server records take priority. Imported open forecasts cannot settle here.')
        if upload:
            try:
                upload.seek(0);log=merge_archive(log,upload)
                st.success('Archive included. Download the combined journal to keep it.')
            except Exception:
                st.error('CSV could not be read. Showing server records only.')
    backup=log.copy()
    for col in ['start','recorded']:backup[col]=pd.to_datetime(backup[col],unit='s',utc=True).dt.tz_convert(ET)
    st.download_button('Save full journal',backup.to_csv(index=False),'market_hub_pro.csv')
    x,y,z=st.columns(3)
    mode=x.selectbox('Calls',['All forecasts','Signals only (55%+)'])
    kind=y.selectbox('Categories',['All categories']+list(GROUPS))
    window=z.selectbox('Ranking period',['30 days','7 days','24 hours'])
    now=int(time.time())
    if kind!='All categories':log=log[log.name.map(TYPE)==kind]
    if mode.startswith('Signals'):log=log[log[['up','down']].max(axis=1)>=.55]
    log=log[log.start>=now-30*86400]
    d=score(log,now)
    spans={'24 hours':86400,'7 days':604800,'30 days':2592000}
    for col,(k,seconds) in zip(st.columns(3),spans.items()):
        part=d[d.start>=now-seconds]
        col.metric(k,f'{part.hit.mean():.1%}' if len(part) else '—')
        col.caption(f'{len(part):,} scored')
    st.caption(f'Last 30 days • {int(log.late.sum())} late excluded • {int(((log.late==0)&log.outcome.isna()).sum())} unresolved. Overall rates weight every recorded interval equally.')
    d=d[d.start>=now-spans[window]]
    if d.empty:
        st.info('No eligible results in this window. Keep Market Hub open through a full interval and allow time for delayed prices.');return
    rows=[]
    for name,g in d.groupby('name'):
        rows.append({'Market':name,'Classes':2 if g.flat.isna().all() else 3,**summary(g),**runs(g),'95% lead range':evidence(g)})
    ranks=pd.DataFrame(rows).sort_values(['Lead (pp)','Count'],ascending=False)
    st.markdown('**Market rankings by lead over the best constant prediction**')
    st.dataframe(ranks,hide_index=True,width='stretch')
    st.caption('The baseline always picks the most common outcome in that sample, chosen in hindsight. Lead is in percentage points. W and L count consecutive correct or incorrect scored calls, skipping missing intervals. Compare markets with the same number of classes.')
    st.caption('95% lead range resamples Eastern calendar days 2,000 times once there are 200 calls across 14 days. A range spanning zero is inconclusive. Exploratory only. Correlation across days and testing many markets can overstate evidence.')
    st.download_button('Save rankings',ranks.to_csv(index=False),'rankings.csv')
    name=st.selectbox('Review one market',sorted(d.name.unique()))
    g=d[d.name==name]
    st.caption('Confidence is the probability of the most likely class. Compare it with observed accuracy. A lower multiclass Brier score is better.')
    for field,title in [('band','By confidence'),('hour','By start hour • Eastern')]:
        with st.expander(title,expanded=field=='band'):
            st.dataframe(pd.DataFrame([{title:str(k),**summary(part)} for k,part in g.groupby(field,observed=True)]),hide_index=True)
    with st.expander('Recent scored calls'):
        recent=g.tail(100).copy()
        recent['Eastern']=pd.to_datetime(recent.start,unit='s',utc=True).dt.tz_convert(ET)
        st.dataframe(recent[['Eastern','up','down','flat','ref','finish','outcome','hit']].iloc[::-1],hide_index=True)


def main():
    st.set_page_config(page_title='Market Hub PRO · 15 minutes',layout='wide')
    a,b=st.columns([4,1])
    a.title('Market Hub PRO')
    a.caption('26 markets  /  Eastern time  /  Delayed quotes  /  Paper research only')
    with b:countdown()
    view=st.radio('View',['Charts','Accuracy'],horizontal=True)
    if view=='Accuracy':accuracy()
    x,y,z=st.columns([2,2,1])
    group=x.selectbox('Show',['All markets']+list(GROUPS))
    focus=y.selectbox('Enlarge chart',['Overview only']+list(SYMS))
    minute=z.selectbox('Detail bars',['5 minutes','1 minute'])=='1 minute'
    board(list(GROUPS) if group=='All markets' else [group],focus,minute)
    with st.expander('How this page works'):
        st.write('This app computes its own forecasts from Yahoo Finance data. It does not read your other apps or their logs. Crypto uses USD quotes and a separate logistic model. Other categories reuse the earlier model designs. Inputs stop 15 minutes before each quarter hour. Later quotes are for display and scoring only. The separate apps and this page may disagree.')
        st.write('Crypto, metals and energy combine lower and unchanged closes. FX and Treasuries separate unchanged closes. NO TRADE means neither directional estimate reached 55%. The dashboard includes all on-time calls in accuracy. Forecasts first saved at least 60 seconds after the start are late. Keep the page open for logging. Server storage can reset. Quotes can be missing, delayed or stale. No verified trading edge or automatic orders.')
if __name__=='__main__':main()
