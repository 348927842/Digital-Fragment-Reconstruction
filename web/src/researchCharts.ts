type Row=Record<string,any>
const colors=['#64748b','#316bcc','#168362','#d87321','#007786']
const schemes=['A','B','C','D','E']
export const researchPlots=['几何完整重建成功率','严格邻接恢复成功率','长边像素 × 目标召回率','长边像素 × 重建时间（秒）','长边像素 × PyTorch 峰值显存（MiB）','R0–R3 目标识别误差传播','D · 尝试与接受次数','D · 拒绝原因','D · 实际与候选上限增益','C / D0 / D1 / D2 · 几何 F1','实用重建成功率','可恢复区域恢复率']
function mean(a:number[]){return a.length?a.reduce((x,y)=>x+y,0)/a.length:null}
export function researchChart(opt:Row,i:number,input:Row[]){
 const rows=input.filter(r=>!r.error)
 opt.tooltip.trigger='axis'
 opt.grid.bottom=42
 const valid=(m:string)=>rows.filter(r=>r.methods[m]&&r.methods[m].feedback?.status!=='fallback')
 const category=(data:string[])=>opt.xAxis={type:'category',data,axisLabel:{hideOverlap:true}}
 const bar=(name:string,data:any[])=>opt.series.push({type:'bar',barMaxWidth:58,name,data})
 function aggregate(list:Row[],get:(r:Row)=>number){
  const groups=new Map<string,number[]>()
  for(const r of list){
   const val=get(r)
   if(!Number.isFinite(val))continue
   const key=r.ids.join('/')
   groups.set(key,[...(groups.get(key)||[]),val])
  }
  return mean([...groups.values()].map(a=>mean(a)!))
 }
 if([12,13,22,23].includes(i)){
  category(schemes)
  const field=({12:'geometricSuccess',13:'strictAdjacency',22:'practicalSuccess',23:'recoverableArea'} as Record<number,string>)[i]
  bar('比例',schemes.map((m,t)=>({value:aggregate(valid(m),r=>r.methods[m][field]),itemStyle:{color:colors[t]}})))
  opt.yAxis.max=1
 }else if(i<=16){
  opt.xAxis.min='dataMin'
  for(const m of schemes)for(const fit of [false,true]){
   const list=valid(m).filter(r=>r.c.propagation&&!!r.c.aspect===fit)
   const xs=[...new Set(list.map(r=>r.c.side))].sort((a,b)=>a-b)
   const data=xs.flatMap(x=>{
    const n=aggregate(list.filter(r=>r.c.side===x),r=>i===14?r.methods[m].yoloR:i===15?['candidates','scoring','assembly','semantic'].reduce((s,k)=>s+r.methods[m][k],0):r.peakGPU==null?NaN:r.peakGPU/2**20)
    return n===null?[]:[[x,n]]
   })
   if(data.length)opt.series.push({type:'line',symbolSize:10,name:m+(fit?' 等比例':' 正方形'),data})
  }
 }else if(i===17){
  category(['R0 原图','R1 缩放','R2 复位','R3 重建'])
  for(const m of schemes){
   const list=valid(m).filter(r=>r.methods[m].stages)
   if(list.length)for(const key of ['precision','recall','f1'])opt.series.push({type:'line',name:m+' '+key,data:[0,1,2,3].map(j=>aggregate(list,r=>r.methods[m].stages[j][key]))})
  }
 }else if(i===21){
  const keys=['C','D0','D1','D2']
  category(keys)
  for(const guarded of [false,true]){
   const data=keys.map(key=>aggregate(valid(key[0]).filter(r=>['D0','D1','D2'].includes(r.c.mode)&&!!r.c.coverageGuard===guarded&&(r.c.mode===key||key==='C')),r=>r.methods[key[0]].geometryF1))
   if(data.some(x=>x!=null))bar(guarded?'覆盖保护':'初次搜索',data)
  }
 }else{
  const list=valid('D').filter(r=>r.methods.D.feedback.rejections)
  const reasons=list.flatMap(r=>r.methods.D.feedback.rejections)
  if(i===19){
   const names=[...new Set<string>(reasons)]
   category(names);opt.xAxis.axisLabel={rotate:24}
   bar('次数',names.map(n=>reasons.filter(x=>x===n).length))
  }else{
   const group=(r:Row)=>r.c.mode+(r.c.coverageGuard?' +':'');const modes=[...new Set<string>(list.map(group))]
   category(modes)
   for(const key of i===18?['attempts','accepted']:['actualGain','oracleGain'])bar(key,modes.map(mode=>aggregate(list.filter(r=>group(r)===mode),r=>r.methods.D.feedback[key])))
  }
 }
 return opt
}
