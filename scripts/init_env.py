"""Create a new local environment with strong independent secrets. Never overwrite."""
import argparse, os, secrets
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); args=p.parse_args()
root=Path(__file__).resolve().parents[1]; path=root/'.env'
lines=['PERSONALIZEIQ_DB=data/personalize.db','PERSONALIZEIQ_HMAC_KEY='+secrets.token_urlsafe(48)]
for r in ('ADMIN','TRAINER','SERVING','VIEWER'): lines.append('PERSONALIZEIQ_'+r+'_TOKEN='+secrets.token_urlsafe(48))
lines+=['PERSONALIZEIQ_DEMO='+str(args.demo).lower(),'PERSONALIZEIQ_URL=http://127.0.0.1:8000']
try:
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
except FileExistsError:raise SystemExit('.env already exists; refusing to rotate credentials or HMAC key')
print('Created .env. Store securely; never commit or share tokens.')
