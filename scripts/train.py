"""Submit a reproducible candidate training job; promotion is separately authorized."""
import argparse,os,json
from pathlib import Path
from dotenv import load_dotenv
import httpx
load_dotenv(Path(__file__).resolve().parents[1]/'.env')
p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
url=os.getenv('PERSONALIZEIQ_URL','http://127.0.0.1:8000')
r=httpx.post(url+'/api/train',headers={'Authorization':'Bearer '+os.environ['PERSONALIZEIQ_TRAINER_TOKEN']},json={'seed':a.seed},timeout=600); r.raise_for_status(); print(json.dumps(r.json(),indent=2))
