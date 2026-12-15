function estimate(spec,row){
 const x=spec.num.map((k,i)=>Math.fround((row[k]-spec.mu[i])/spec.sigma[i]))
 for(const [key,options] of Object.entries(spec.cat))for(const option of options)x.push(Number(row[key]===option))
 let sum=0
 for(const tree of spec.trees){
  let node=tree[0]
  while(node[0]>=0)node=tree[x[node[0]]<=node[1]?node[2]:node[3]]
  sum+=node[1]
 }
 return sum/spec.trees.length
}
if(typeof module!=='undefined')module.exports=estimate
