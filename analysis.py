import pandas as pd,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score,davies_bouldin_score,mean_absolute_error,mean_squared_error,r2_score
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path
p=Path('/mnt/data/retail_results'); d=pd.read_csv('/mnt/data/retail_stratified_subset.csv',parse_dates=['InvoiceDate']); b=pd.read_csv('/mnt/data/retail_sampling_bands.csv'); u=d.drop_duplicates(); c=u[(u.Quantity>0)&(u.Price>0)&~u.Invoice.astype(str).str.startswith('C')].copy(); c['Revenue']=c.Quantity*c.Price
stats={'raw_rows':len(d),'duplicates':len(d)-len(u),'negative_quantity_raw':int((d.Quantity<0).sum()),'nonpositive_price_raw':int((d.Price<=0).sum()),'missing_cells':int(d.isna().sum().sum()),'clean_rows':len(c),'customers':c['Customer ID'].nunique(),'positive_revenue':c.Revenue.sum()}; pd.Series(stats).to_csv(p/'profiling.csv'); c.to_csv(p/'retail_cleaned.csv',index=False)
def features(t,days=180):
 a=c[(c.InvoiceDate<t)&(c.InvoiceDate>=t-pd.Timedelta(days=days))]; f=a.groupby('Customer ID').agg(Recency=('InvoiceDate',lambda x:(t-x.max()).total_seconds()/86400),Frequency=('Invoice','nunique'),Monetary=('Revenue','sum'),Quantity=('Quantity','sum')); return f
f=features(pd.Timestamp('2011-12-10'),730); X=StandardScaler().fit_transform(np.log1p(f[['Recency','Frequency','Monetary']])); scores=[]; models={}
for k in range(2,11):
 m=KMeans(n_clusters=k,n_init=20,random_state=42).fit(X); models[k]=m; scores.append([k,silhouette_score(X,m.labels_),davies_bouldin_score(X,m.labels_),m.inertia_])
s=pd.DataFrame(scores,columns=['k','Silhouette','Davies_Bouldin','WCSS']); s.to_csv(p/'cluster_evaluation.csv',index=False); k=int(s.loc[s.Silhouette.idxmax(),'k']); f['Cluster']=models[k].labels_; f.to_csv(p/'retail_rfm.csv'); profiles=f.groupby('Cluster').agg(Customers=('Monetary','size'),Recency=('Recency','median'),Frequency=('Frequency','median'),Monetary=('Monetary','median')); profiles.to_csv(p/'cluster_profiles.csv')
def snap(t):
 t=pd.Timestamp(t); a=features(t); y=c[(c.InvoiceDate>=t)&(c.InvoiceDate<t+pd.Timedelta(days=90))].groupby('Customer ID').Revenue.sum(); a['Target']=y.reindex(a.index).fillna(0); a['Snapshot']=t; return a.reset_index()
train=pd.concat([snap(t) for t in ['2010-06-01','2010-09-01','2010-12-01','2011-03-01','2011-06-01']]); test=snap('2011-09-11'); cols=['Recency','Frequency','Monetary','Quantity']; val=train[train.Snapshot==pd.Timestamp('2011-06-01')]; tr=train[train.Snapshot<pd.Timestamp('2011-06-01')]; tuning=[]
for n in [100,200,300]:
 for depth in [5,10,15]:
  m=RandomForestRegressor(n_estimators=n,max_depth=depth,random_state=42,n_jobs=2).fit(tr[cols],tr.Target); tuning.append([n,depth,mean_absolute_error(val.Target,m.predict(val[cols]))])
tune=pd.DataFrame(tuning,columns=['Trees','Depth','Validation_MAE']); tune.to_csv(p/'rf_tuning.csv',index=False); best=tune.loc[tune.Validation_MAE.idxmin()]; m=RandomForestRegressor(n_estimators=int(best.Trees),max_depth=int(best.Depth),random_state=42,n_jobs=2).fit(train[cols],train.Target); test['Predicted']=m.predict(test[cols]); test['Baseline']=test.Monetary/2; test.to_csv(p/'retail_prediction.csv',index=False); train.to_csv(p/'training_snapshots.csv',index=False)
metrics=pd.DataFrame([[name,mean_absolute_error(test.Target,test[col]),mean_squared_error(test.Target,test[col])**.5,r2_score(test.Target,test[col])] for name,col in [('Random Forest','Predicted'),('Historical run rate','Baseline')]],columns=['Model','MAE','RMSE','R2']); metrics.to_csv(p/'prediction_metrics.csv',index=False)
plt.style.use('seaborn-v0_8-whitegrid')
def save(name):
 plt.tight_layout(); plt.savefig(p/(name+'.png'),dpi=180,bbox_inches='tight'); plt.close()
band=d.merge(b,on='Customer ID').groupby('Sampling Band').size().reindex(['Low','Medium','High']); band.plot.bar(color=['#8194a5','#d3a04c','#267d78']); plt.ylabel('Transactions'); plt.title('Sample transaction distribution'); save('02_sampling_distribution')
plt.bar(['Raw','Deduplicated','Cleaned'],[len(d),len(u),len(c)]); plt.ylabel('Records'); plt.title('Data preprocessing attrition'); save('03_preprocessing')
fig,ax=plt.subplots(1,3,figsize=(12,3.5));
for a,col in zip(ax,['Silhouette','Davies_Bouldin','WCSS']): a.plot(s.k,s[col],marker='o'); a.axvline(k,ls='--',color='gray'); a.set(xlabel='k',title=col)
save('04_2_cluster_optimisation')
plt.figure(figsize=(7,6)); plt.scatter(test.Target,test.Predicted,alpha=.65); mx=max(test.Target.max(),test.Predicted.max()); plt.plot([0,mx],[0,mx],'--',color='gray'); plt.xlabel('Actual 90-day revenue (£)'); plt.ylabel('Predicted revenue (£)'); plt.title('Random Forest: held-out customer revenue'); save('04_3_actual_predicted')
plt.scatter(f.Frequency,f.Monetary,c=f.Cluster,cmap='tab10',alpha=.7); plt.xscale('log'); plt.yscale('log'); plt.xlabel('Invoices'); plt.ylabel('Revenue (£)'); plt.title('Customer clusters'); save('05_clusters')
plt.bar(cols,m.feature_importances_); plt.ylabel('Impurity-based importance'); plt.title('Random Forest feature importance'); save('05_feature_importance')
plt.scatter(test.Predicted,test.Target-test.Predicted,alpha=.6); plt.axhline(0,color='gray'); plt.xlabel('Predicted (£)'); plt.ylabel('Residual (£)'); save('05_residuals')
c.set_index('InvoiceDate').Revenue.resample('MS').sum().plot(marker='o'); plt.ylabel('Positive revenue (£)'); plt.title('Monthly sampled sales'); save('06_monthly_revenue')
c.groupby('Country').Revenue.sum().nlargest(10).sort_values().plot.barh(); plt.xlabel('Positive revenue (£)'); plt.title('Top markets in sampled data'); save('06_country_revenue')
print(stats); print(s); print(profiles); print(metrics); print(best); print(len(train),len(test))
