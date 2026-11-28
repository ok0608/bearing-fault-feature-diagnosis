# -*- coding: utf-8 -*-
"""CWRU bearing fault feature extraction and classification pipeline.
Run: python src/pipeline.py --data_dir data/raw --output_dir results
"""
import os, argparse, json
import numpy as np, pandas as pd, scipy.io as sio, scipy.signal as sig
from scipy.stats import skew, kurtosis
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

FILES={97:0,105:1,118:2,130:3}
LABELS={0:"正常",1:"内圈故障",2:"滚动体故障",3:"外圈故障"}
NAMES=["均值","标准差","均方根","峰峰值","偏度","峭度","峰值因子","波形因子","裕度因子",
"频谱质心","频谱均方根频率","0-500Hz能量比","500-1500Hz能量比","1500-3000Hz能量比","3000-6000Hz能量比"]

def read_signal(path):
    mat=sio.loadmat(path)
    key=next(k for k in mat if k.endswith("_DE_time"))
    return np.asarray(mat[key]).ravel()

def features(x,fs=12000):
    x=np.asarray(x,dtype=float); x=x-np.mean(x)
    rms=np.sqrt(np.mean(x*x)); ax=np.abs(x); ma=np.mean(ax)
    s=np.abs(np.fft.rfft(x)); f=np.fft.rfftfreq(len(x),1/fs); p=s*s; p=p/(p.sum()+1e-12)
    bands=[np.sum(p[(f>=lo)&(f<hi)]) for lo,hi in [(0,500),(500,1500),(1500,3000),(3000,6000)]]
    return [np.mean(x),np.std(x),rms,np.ptp(x),skew(x),kurtosis(x,fisher=False),
    np.max(ax)/(rms+1e-12),rms/(ma+1e-12),(np.sqrt(np.mean(np.sqrt(ax)))**2)/(ma+1e-12),
    np.sum(f*p),np.sqrt(np.sum(f*f*p)),*bands]

def main(data_dir,output_dir):
    os.makedirs(output_dir,exist_ok=True)
    rows=[]
    for fid,label in FILES.items():
        path=os.path.join(data_dir,f"{fid}.mat")
        if not os.path.exists(path): raise FileNotFoundError(path)
        x=read_signal(path)
        if fid==97: x=sig.resample_poly(x,1,4) # 48 kHz -> 12 kHz
        for wi in range(len(x)//1024):
            rows.append([fid,label,wi,*features(x[wi*1024:(wi+1)*1024])])
    df=pd.DataFrame(rows,columns=["file_id","class_id","window_index",*NAMES])
    os.makedirs(os.path.join(output_dir,"processed"),exist_ok=True)
    df.to_csv(os.path.join(output_dir,"processed","features_4class.csv"),index=False,encoding="utf-8-sig")
    X=df[NAMES].to_numpy(float); y=df.class_id.to_numpy(int)
    tr=[]; te=[]
    for c in range(4):
        ids=np.where(y==c)[0]; cut=int(len(ids)*.7); tr.extend(ids[:cut]); te.extend(ids[cut:])
    tr=np.asarray(tr); te=np.asarray(te)
    scaler=StandardScaler(); A=scaler.fit_transform(X[tr]); B=scaler.transform(X[te])
    mi=mutual_info_classif(A,y[tr],random_state=42); idx=np.argsort(mi)[::-1][:8]
    pca=PCA(n_components=.95,svd_solver="full"); Ap=pca.fit_transform(A[:,idx]); Bp=pca.transform(B[:,idx])
    variants=[("全部15维特征+SVM",A,B),("互信息Top8+SVM",A[:,idx],B[:,idx]),("互信息Top8+PCA(95%)+SVM",Ap,Bp)]
    results=[]
    for name,a,b in variants:
        model=SVC(C=10,gamma="scale",kernel="rbf"); model.fit(a,y[tr]); pred=model.predict(b)
        results.append({"方法":name,"准确率":accuracy_score(y[te],pred),
        "宏平均精确率":precision_score(y[te],pred,average="macro",zero_division=0),
        "宏平均召回率":recall_score(y[te],pred,average="macro",zero_division=0),
        "宏平均F1":f1_score(y[te],pred,average="macro",zero_division=0)})
    pd.DataFrame(results).to_csv(os.path.join(output_dir,"实验指标.csv"),index=False,encoding="utf-8-sig")
    pd.DataFrame(confusion_matrix(y[te],pred),index=[LABELS[i] for i in range(4)],
    columns=[LABELS[i] for i in range(4)]).to_csv(os.path.join(output_dir,"混淆矩阵.csv"),encoding="utf-8-sig")
    pd.DataFrame({"特征名称":NAMES,"互信息":mi}).sort_values("互信息",ascending=False).to_csv(
    os.path.join(output_dir,"互信息特征排序.csv"),index=False,encoding="utf-8-sig")
    print(pd.DataFrame(results).to_string(index=False))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data_dir",default="data/raw"); ap.add_argument("--output_dir",default="results")
    a=ap.parse_args(); main(a.data_dir,a.output_dir)
