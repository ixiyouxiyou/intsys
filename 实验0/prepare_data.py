import hashlib,json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).parent
DATA=ROOT/'data'
def main():
 DATA.mkdir(exist_ok=True)
 X,y=load_digits(return_X_y=True)
 idx=np.arange(len(y))
 rest,test=train_test_split(idx,test_size=.2,stratify=y,random_state=0)
 train,val=train_test_split(rest,test_size=.25,stratify=y[rest],random_state=0)
 payload={'train':train.tolist(),'val':val.tolist(),'test':test.tolist(),'split_seed':0}
 path=DATA/'split.json'; path.write_text(json.dumps(payload),encoding='utf-8')
 h=hashlib.sha256(path.read_bytes()).hexdigest()
 manifest={'dataset':'sklearn.load_digits','sklearn_version':__import__('sklearn').__version__,'records':len(y),'features':int(X.shape[1]),'classes':10,'feature_scale':'divide by 16','split_sizes':{'train':len(train),'val':len(val),'test':len(test)},'split_seed':0,'split_sha256':h}
 (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
