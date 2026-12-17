"""Deterministic offline training. No LLMs, raw identities, or sensitive features."""
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import normalize
import torch
from torch import nn

CHANNELS = ('web','email','sms','ads')

def _rank_metrics(scores, positives, k=10):
    order = np.argsort(-scores, kind='stable')[:k]
    hits = np.array([int(i in positives) for i in order])
    ideal = min(len(positives), k)
    return np.array([hits.sum()/len(order), hits.sum()/len(positives),
                     (hits/np.log2(np.arange(len(hits))+2)).sum()/sum(1/np.log2(np.arange(ideal)+2)),
                     1/(np.flatnonzero(hits)[0]+1) if hits.any() else 0.]), set(order.tolist())

class TwoTower(nn.Module):
    def __init__(self, users, items, features, dim=16):
        super().__init__()
        self.user = nn.Embedding(users+1, dim, padding_idx=0)
        self.item = nn.Embedding(items, dim)
        self.content = nn.Linear(features, dim, bias=False)
        self.bias = nn.Embedding(items, 1)
    def forward(self, u, i, content):
        a = self.user(u)
        b = self.item(i)+self.content(content[i])
        return (a*b).sum(1)/(a.shape[1]**.5)+self.bias(i).flatten()

def fit_tower(prefix, users, items, content, seed):
    torch.manual_seed(seed); torch.set_num_threads(1)
    net=TwoTower(len(users),len(items),content.shape[1]); opt=torch.optim.Adam(net.parameters(),lr=.035)
    u=torch.tensor([users[e['uid']]+1 for e in prefix]); i=torch.tensor([items[e['item_id']] for e in prefix]); y=torch.tensor([e['clicked'] for e in prefix],dtype=torch.float32)
    c=torch.tensor(content,dtype=torch.float32); gen=torch.Generator().manual_seed(seed)
    for _ in range(12):
        for ix in torch.randperm(len(y),generator=gen).split(256):
            opt.zero_grad(); loss=nn.functional.binary_cross_entropy_with_logits(net(u[ix],i[ix],c),y[ix]); loss.backward(); opt.step()
    with torch.no_grad():
        return net.user.weight.numpy().copy(), (net.item.weight+net.content(c)).numpy().copy(), net.bias.weight.numpy().flatten().copy()

def features(m, uid, channel):
    n=len(m['items']); u=m['users'].get(uid,-1)
    if u>=0:
        affinity=m['profile'][u] @ m['content'].T
        cf=m['user_cf'][u] @ m['item_cf'].T
        tower=m['tower_u'][u+1] @ m['tower_i'].T / np.sqrt(m['tower_i'].shape[1])+m['tower_bias']
        rate=m['user_rate'][u]; activity=m['user_activity'][u]
    else:
        affinity=np.zeros(n); cf=np.zeros(n); tower=m['tower_bias']; rate=m['global_rate']; activity=0.
    ctx=np.tile([float(channel==x) for x in CHANNELS],(n,1))
    return np.column_stack([m['pop'],affinity,cf,tower,np.full(n,rate),np.full(n,activity),m['item_activity'],ctx])

def scores(m, uid, channel='web'):
    f=features(m,uid,channel)
    def scale(x):
        r=np.ptp(x); return (x-x.min())/r if r>1e-12 else np.zeros_like(x)
    ctr=m['ctr'].predict_proba(f)[:,1]; conversion=ctr*m['conversion'].predict_proba(f)[:,1]
    rank=m['rank'].decision_function(f)
    hybrid=.15*scale(f[:,0])+.15*scale(f[:,1])+.15*scale(f[:,2])+.25*scale(f[:,3])+.30*scale(rank)
    return {'popularity':f[:,0], 'content':f[:,1], 'collaborative':f[:,2], 'two_tower':f[:,3], 'learning_to_rank':rank,'hybrid':hybrid,'ctr':ctr,'conversion':conversion}

def train(events, catalog, seed=42):
    if len(events)<100 or len(catalog)<2: raise ValueError('Need at least 100 labeled impressions and two catalog items')
    events=sorted(events,key=lambda e:(e['ts'],e['event_id']))
    times=sorted({e['ts'] for e in events})
    if len(times)<10: raise ValueError('Need at least ten distinct timestamps for chronological split')
    cuts=[times[int(len(times)*p)] for p in (.40,.65,.80)]
    prefix=[e for e in events if e['ts']<cuts[0]]; supervised=[e for e in events if cuts[0]<=e['ts']<cuts[1]]; val=[e for e in events if cuts[1]<=e['ts']<cuts[2]]; test=[e for e in events if e['ts']>=cuts[2]]
    if min(map(len,(prefix,supervised,val,test)))<10: raise ValueError('Each chronological split needs at least ten impressions')
    if len({e['clicked'] for e in prefix})<2: raise ValueError('Prefix needs both clicked and unclicked impressions')
    ids=sorted(catalog); items={x:i for i,x in enumerate(ids)}; users={x:i for i,x in enumerate(sorted({e['uid'] for e in prefix}))}
    categories=sorted({catalog[x]['category'] for x in ids}); cats={c:i for i,c in enumerate(categories)}
    content=np.eye(len(categories))[[cats[catalog[x]['category']] for x in ids]]
    ui=np.zeros((len(users),len(ids))); exposures=np.zeros_like(ui)
    for e in prefix:
        u,i=users[e['uid']],items[e['item_id']]; exposures[u,i]+=1; ui[u,i]+=e['clicked']
    rate=(ui.sum()+1)/(exposures.sum()+2); pop=(ui.sum(0)+5*rate)/(exposures.sum(0)+5)
    # Use only the prefix for learned representations and aggregate features.
    dim=max(1,min(12,len(ids)-1,len(users)))
    svd=TruncatedSVD(n_components=dim,random_state=seed); ucf=svd.fit_transform(csr_matrix(np.log1p(ui))); icf=svd.components_.T
    tu,ti,tb=fit_tower(prefix,users,items,content,seed)
    m={'items':ids,'users':users,'categories':categories,'content':content,'profile':normalize(ui@content), 'user_cf':ucf,'item_cf':icf,'tower_u':tu,'tower_i':ti,'tower_bias':tb,'pop':pop,'global_rate':rate,'user_rate':(ui.sum(1)+5*rate)/(exposures.sum(1)+5),'user_activity':np.log1p(exposures.sum(1)),'item_activity':np.log1p(exposures.sum(0)),'cuts':cuts,'counts':{'prefix':len(prefix),'supervised':len(supervised),'validation':len(val),'test':len(test)},'seed':seed}
    def matrix(rows):
        cache={}; out=[]
        for e in rows:
            key=e['uid'],e['channel']
            if key not in cache: cache[key]=features(m,*key)
            out.append(cache[key][items[e['item_id']]])
        return np.array(out)
    x=matrix(supervised)
    click_labels=np.array([e['clicked'] for e in supervised]); conv_labels=np.array([e['converted'] for e in supervised]); clicked_mask=click_labels==1
    if len(set(click_labels))<2 or len(set(conv_labels[clicked_mask]))<2: raise ValueError('Need both click classes and both conversion classes among clicked impressions in supervised split')
    m['ctr']=LogisticRegression(max_iter=500,random_state=seed).fit(x,click_labels)
    m['conversion']=LogisticRegression(max_iter=500,random_state=seed).fit(x[clicked_mask],conv_labels[clicked_mask])
    # Pairwise learning-to-rank: clicked versus unclicked impressions for the same user/channel.
    groups=defaultdict(lambda:[[],[]]); rng=np.random.default_rng(seed)
    for j,e in enumerate(supervised): groups[(e['uid'],e['channel'])][e['clicked']].append(j)
    pairs=[]
    for neg,pos in groups.values():
        if neg and pos:
            for p in pos:
                for n in rng.choice(neg,size=min(3,len(neg)),replace=False): pairs.append(x[p]-x[n])
    if not pairs: raise ValueError('Need positive/negative within-user impression pairs for ranking')
    d=np.array(pairs); m['rank']=LogisticRegression(fit_intercept=False,max_iter=500,random_state=seed).fit(np.vstack([d,-d]),np.r_[np.ones(len(d)),np.zeros(len(d))]); m['pair_count']=len(d)
    def evaluate(rows):
        relevant=defaultdict(set)
        for e in rows:
            if e['clicked']: relevant[e['uid']].add(items[e['item_id']])
        methods=['popularity','content','collaborative','two_tower','learning_to_rank','hybrid']; totals={a:[] for a in methods}; coverage={a:set() for a in methods}
        for uid,pos in relevant.items():
            s=scores(m,uid)
            for a in methods:
                r,c=_rank_metrics(s[a],pos); totals[a].append(r); coverage[a].update(c)
        if not relevant: raise ValueError('Need clicked items in validation and test')
        report={a:dict(zip(['precision_at_10','recall_at_10','ndcg_at_10','mrr_at_10'],np.mean(totals[a],axis=0).tolist()))|{'coverage':len(coverage[a])/len(ids)} for a in methods}
        xx=matrix(rows); classification={}
        for name,label in [('ctr','clicked'),('conversion','converted')]:
            y=[e[label] for e in rows]; p=m[name].predict_proba(xx)[:,1]
            if name=='conversion': p=p*m['ctr'].predict_proba(xx)[:,1]
            classification[name]={'auc':float(roc_auc_score(y,p)) if len(set(y))>1 else None,'log_loss':float(log_loss(y,p,labels=[0,1])),'positives':int(sum(y))}
        return {'ranking':report,'classification':classification,'evaluated_users':len(relevant),'impressions':len(rows)}
    metrics={'validation':evaluate(val),'test':evaluate(test),'split_counts':m['counts'],'cutoffs':cuts,'ranking_pairs':len(d),'feature_version':'prefix-v1','catalog_items':len(ids),'known_users':len(users)}
    # Gate uses validation ONLY; test is reported, never used for automatic promotion.
    metrics['promotion_gate']=bool(metrics['validation']['ranking']['hybrid']['ndcg_at_10']>=metrics['validation']['ranking']['popularity']['ndcg_at_10'] and all(metrics['validation']['classification'][a]['auc'] is not None for a in ('ctr','conversion')))
    m['segments']={categories[int(np.argmax(p))] if p.any() else 'unknown':0 for p in m['profile']}
    for p in m['profile']:
        key=categories[int(np.argmax(p))] if p.any() else 'unknown'; m['segments'][key]+=1
    m['training_ctr']=float(np.mean([e['clicked'] for e in prefix])); m['training_conversion']=float(np.mean([e['converted'] for e in prefix]))
    m['reference_prediction_bins']=np.histogram(m['ctr'].predict_proba(matrix(val))[:,1],bins=np.linspace(0,1,11))[0].tolist()
    m['activity_segments']={'low':int((exposures.sum(1)<10).sum()),'medium':int(((exposures.sum(1)>=10)&(exposures.sum(1)<50)).sum()),'high':int((exposures.sum(1)>=50).sum())}
    return m,metrics
