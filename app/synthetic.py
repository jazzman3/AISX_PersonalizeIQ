"""Synthetic behavioral data: artificial category preferences, not real consumers."""
from datetime import datetime,timezone,timedelta
import numpy as np

def dataset(seed=42,n=10000,users=80,items=60):
    rng=np.random.default_rng(seed); categories=['books','outdoors','home','music','garden','games']; channels=['web','email','sms','ads']
    catalog=[{'id':f'i{i:03d}','category':categories[i%6]} for i in range(items)]; events=[]; start=datetime(2025,1,1,tzinfo=timezone.utc)
    for t in range(n):
        u=int(rng.integers(users)); i=int(rng.integers(items)); match=u%6==i%6; click=bool(rng.random()<(.76 if match else .045)); conv=bool(click and rng.random()<(.45 if match else .12))
        events.append({'event_id':f'e{t:06d}','user_id':f'u{u:03d}','item_id':f'i{i:03d}','timestamp':(start+timedelta(seconds=t)).isoformat(),'channel':channels[int(rng.integers(4))],'clicked':click,'converted':conv,'consent':True})
    return catalog,events
