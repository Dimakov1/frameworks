"""Учебные реализации моделей. Алгоритмы обучения написаны на NumPy."""
import numpy as np

class KNN:
    def __init__(self, task, n_neighbors=5, weights='uniform'):
        self.task, self.k, self.weights = task, n_neighbors, weights
    def fit(self, X, y):
        self.X, self.y = np.asarray(X), np.asarray(y); return self
    def predict(self, X):
        out=[]
        for x in np.asarray(X):
            d=np.linalg.norm(self.X-x,axis=1); idx=np.argsort(d,kind='stable')[:self.k]
            w=np.ones(len(idx))
            if self.weights=='distance':
                w=(d[idx]==0).astype(float) if np.any(d[idx]==0) else 1/d[idx]
            p=np.average(self.y[idx],weights=w)
            out.append(int(p>0.5) if self.task=='classification' else p)
        return np.array(out)

class Linear:
    def __init__(self, task, C=1.0, max_iter=3000):
        self.task,self.C,self.max_iter=task,C,max_iter
    def fit(self,X,y):
        X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float)
        # Внутреннее масштабирование улучшает обусловленность, не меняя линейную модель.
        self.mu=X.mean(0); self.sd=X.std(0); self.sd[self.sd==0]=1
        A=np.c_[np.ones(len(X)),(X-self.mu)/self.sd]
        if self.task=='regression':
            # Решение МНК через псевдообратную матрицу (SVD).
            self.w=np.linalg.pinv(A)@y
        else:
            # Градиентный спуск по log-loss с L2-штрафом в исходном масштабе.
            penalty=np.r_[0,1/(self.C*len(y)*self.sd**2)]
            step=1/(np.linalg.norm(A,2)**2/(4*len(y))+penalty.max())
            self.w=np.zeros(A.shape[1])
            for _ in range(self.max_iter):
                p=1/(1+np.exp(-np.clip(A@self.w,-40,40)))
                grad=A.T@(p-y)/len(y)+penalty*self.w
                self.w-=step*grad
                if np.linalg.norm(grad)<1e-8: break
        return self
    def predict(self,X):
        p=np.c_[np.ones(len(X)),(np.asarray(X)-self.mu)/self.sd]@self.w
        return (p>0).astype(int) if self.task=='classification' else p

class Tree:
    def __init__(self, task, max_depth=None, min_samples_leaf=1, max_features=None, random_state=42):
        self.task,self.depth,self.leaf,self.mf,self.seed=task,max_depth,min_samples_leaf,max_features,random_state
    def fit(self,X,y):
        X=np.asarray(X,float); y=np.asarray(y,float); self.rng=np.random.default_rng(self.seed)
        self.root=self._grow(X,y,0); return self
    def _grow(self,X,y,depth):
        n,p=X.shape; mean=y.mean(); node=[float(mean)]
        if n<2*self.leaf or np.all(y==y[0]) or (self.depth is not None and depth>=self.depth): return node
        # Gini для бинарной классификации пропорционален дисперсии 0/1;
        # для регрессии минимизируем взвешенную сумму квадратов ошибок.
        parent=np.sum((y-mean)**2); best=parent; split=None
        m=p if self.mf is None else max(1,int(np.sqrt(p))) if self.mf=='sqrt' else max(1,int(p*self.mf))
        for j in self.rng.choice(p,m,replace=False):
            order=np.argsort(X[:,j],kind='stable'); x=X[order,j]; t=y[order]
            k=np.arange(1,n); valid=(x[:-1]<x[1:])&(k>=self.leaf)&(n-k>=self.leaf)
            if not valid.any(): continue
            s=np.cumsum(t)[:-1]; ss=np.cumsum(t*t)[:-1]; total=t.sum(); sq=t@t
            loss=ss-s*s/k+sq-ss-(total-s)**2/(n-k); loss[~valid]=np.inf
            i=int(np.argmin(loss))
            if loss[i]<best-1e-10: best=loss[i]; split=(j,(x[i]+x[i+1])/2)
        if split is None: return node
        j,threshold=split; mask=X[:,j]<=threshold
        return [float(mean),j,threshold,self._grow(X[mask],y[mask],depth+1),self._grow(X[~mask],y[~mask],depth+1)]
    def predict_value(self,X):
        def one(x):
            n=self.root
            while len(n)>1: n=n[3] if x[n[1]]<=n[2] else n[4]
            return n[0]
        return np.array([one(x) for x in np.asarray(X)])
    def predict(self,X):
        p=self.predict_value(X); return (p>0.5).astype(int) if self.task=='classification' else p

class Forest:
    def __init__(self,task,n_estimators=30,max_depth=None,min_samples_leaf=1,max_features=None,random_state=42):
        self.task,self.n,self.depth,self.leaf,self.mf,self.seed=task,n_estimators,max_depth,min_samples_leaf,max_features,random_state
    def fit(self,X,y):
        X=np.asarray(X); y=np.asarray(y); rng=np.random.default_rng(self.seed); self.trees=[]
        for _ in range(self.n):
            idx=rng.integers(0,len(y),len(y)); t=Tree(self.task,self.depth,self.leaf,self.mf,int(rng.integers(2**31)))
            self.trees.append(t.fit(X[idx],y[idx]))
        return self
    def predict(self,X):
        p=np.mean([t.predict_value(X) for t in self.trees],axis=0)
        return (p>0.5).astype(int) if self.task=='classification' else p

class Boosting:
    def __init__(self,task,n_estimators=40,learning_rate=.1,max_depth=3,min_samples_leaf=1,random_state=42):
        self.task,self.n,self.lr,self.depth,self.leaf,self.seed=task,n_estimators,learning_rate,max_depth,min_samples_leaf,random_state
    def fit(self,X,y):
        X=np.asarray(X); y=np.asarray(y,float); self.trees=[]
        p=np.clip(y.mean(),1e-6,1-1e-6); self.base=np.log(p/(1-p)) if self.task=='classification' else y.mean()
        f=np.full(len(y),self.base)
        for i in range(self.n):
            if self.task=='classification':
                p=1/(1+np.exp(-np.clip(f,-40,40))); residual=y-p
            else: residual=y-f
            tree=Tree('regression',self.depth,self.leaf,random_state=self.seed+i).fit(X,residual)
            if self.task=='classification':
                # Пересчитываем значения листьев по шагу Ньютона для log-loss.
                groups={}
                for j,x in enumerate(X):
                    node=tree.root
                    while len(node)>1: node=node[3] if x[node[1]]<=node[2] else node[4]
                    groups.setdefault(id(node),(node,[]))[1].append(j)
                for node,idx in groups.values(): node[0]=float(residual[idx].sum()/max((p[idx]*(1-p[idx])).sum(),1e-12))
            f+=self.lr*tree.predict_value(X); self.trees.append(tree)
        return self
    def predict(self,X):
        f=self.base+self.lr*np.sum([t.predict_value(X) for t in self.trees],axis=0)
        return (f>0).astype(int) if self.task=='classification' else f
