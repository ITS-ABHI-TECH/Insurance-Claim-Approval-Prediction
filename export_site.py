from app import *
import shutil
out=Path('../atlas/dist')
out.mkdir(parents=True,exist_ok=True)
shutil.copytree('static',out/'static',dirs_exist_ok=True)
shutil.copy(Path(plotly.__file__).parent/'package_data/plotly.min.js',out/'plotly.js')
for prefix,m,d in [('',approval_model,decisions),('/policy',model,data)]:
    key=d['target']
    sc=m[0].transformers_[0][1][-1]
    trees=[]
    for est in m[-1].estimators_:
        t=est.tree_
        trees.append([[int(f),float(v)] if f<0 else [int(f),float(th),int(l),int(r)] for f,th,l,r,v in zip(t.feature,t.threshold,t.children_left,t.children_right,t.value[:,0,1])])
    spec=dict(mu=sc.mean_.tolist(),sigma=sc.scale_.tolist(),num=list(d['limits']),cat=d['options'],trees=trees)
    (out/(key+'.json')).write_text(json.dumps(spec,separators=(',',':')))
    df=pd.read_csv('data/raw/'+('insurance_claims_dataset.csv' if not prefix else 'Insurance claims data.csv'))
    df.columns=df.columns.str.lower()
    inputs=df[list(m.feature_names_in_)].sample(200,random_state=42)
    Path('/tmp/'+key+'.check').write_text(json.dumps([inputs.to_dict('records'),m.predict_proba(inputs)[:,1].tolist()]))
    for p in pages:
        html=app.test_client().get(prefix+'/'+p).get_data(as_text=True)
        for pre in ['', '/policy']:
            for pg in pages:
                html=html.replace('href="'+pre+'/'+pg+'"','href="'+pre+'/'+pg+'.html"')
        path=out/(prefix+'/'+p+'.html').lstrip('/')
        path.parent.mkdir(exist_ok=True)
        html=html.replace('const D=', 'window.browserScoring=true;const D=')
        path.write_text(html)
        if not prefix and p=='Overview':(out/'index.html').write_text(html)
