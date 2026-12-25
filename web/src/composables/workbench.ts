import { computed, inject, nextTick, onMounted, onUnmounted, provide, ref, watch, type InjectionKey, type TemplateRef } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { storeToRefs } from 'pinia'
import { api, requireCeSupport } from '../api/workbench'
import { useSelectionStore } from '../stores/selection'
import type VisionDialog from '../VisionDialog.vue'
import type { Piece, Album, Group, Comparison, SeamZone, Job, JobRow } from '../types/workbench'

// Keep one session alive while route views mount and unmount.
type VisionRef = TemplateRef<InstanceType<typeof VisionDialog>>
function createWorkbench(vision: VisionRef) {
  const route = useRoute()
  const router = useRouter()
  const schemeNames:Record<string,string>={pixel:'A · 轮廓＋像素差＋贪心',cnn:'B · 轮廓＋CNN＋贪心',soft:'C · 轮廓＋CNN＋全局一致性',fusion:'E · 轮廓＋CNN＋像素差＋全局一致性'}
  const seamDialog=ref<HTMLDialogElement>()
  const seamFragments=ref<string[]>([])
  const seamPiece=ref('')
  const seamCut=ref<string>()
  const cutNames:Record<string,string>={grid:'规则切片 · 3×3',irregular:'不规则切片 · 9 片'}
  const pendingMethods=computed(()=>(seamCut.value?job.value?.cuts?.find(c=>c.cut===seamCut.value)?.comparison:job.value?.comparison)?.filter(m=>m.pending.some(p=>p.id===seamPiece.value)).map(m=>schemeNames[m.method])??[])
  const seamZones=ref<SeamZone[]>([])
  const seamZone=ref('')
  const seamIds=ref<number[]>([])
  const seamLoading=ref(false)
  const seamError=ref('')
  let seamRequest=0
  function cancelSeamRequest(){seamRequest++}
  const seamOptions=computed(()=>seamZones.value.find(s=>s.zone===seamZone.value)?.candidates??[])
  function pickZone(zone:string){
    seamZone.value=zone
    const options=seamOptions.value
    const pixel=options.find(c=>c.pixel_rank===1)
    const cnn=options.find(c=>c.cnn_rank===1 && c.id!==pixel?.id)??options.find(c=>c.pixel_rank===2)
    seamIds.value=[pixel?.id??-1,cnn?.id??-1]
  }
  async function loadSeams(){
    const id=++seamRequest
    seamZones.value=[];seamZone.value='';seamIds.value=[];seamError.value='';seamLoading.value=true
    try{
      const zones=await api<SeamZone[]>('/jobs/'+job.value?.id+'/seams?fragment='+encodeURIComponent(seamPiece.value)+(seamCut.value?'&cut='+seamCut.value:''))
      if(id!==seamRequest)return
      seamZones.value=zones
      pickZone((zones.find(z=>z.candidates.some(c=>c.pixel_rank===1&&c.cnn_rank!==1))??zones[0])?.zone??'')
    }catch(e){if(id===seamRequest)seamError.value=String(e)}
    finally{if(id===seamRequest)seamLoading.value=false}
  }
  function inspect(fragments:string[],cut?:string){
    seamCut.value=cut
    seamFragments.value=fragments;seamPiece.value=fragments[0]??''
    seamDialog.value?.showModal()
    void loadSeams()
  }

  const ceOnly=ref(false)
  const comparisonTab=ref('pixel')
  const visibleComparisons=computed(()=>job.value?.cuts
    ? job.value.cuts.flatMap(c=>c.comparison.filter(m=>m.method===comparisonTab.value).map(m=>({...m,cut:c.cut})))
    : job.value?.comparison??[])
  const pairedSeed=ref('731')

  function analyze(group:Group,index:number,comparison?:Comparison){
    const methods=comparison?.cut
      ? job.value?.cuts?.find(c=>c.cut===comparison.cut)?.comparison
      : job.value?.comparison
    const items=methods?.flatMap(m=>m.groups.map((g,i)=>({
      url:g.url,title:schemeNames[m.method]+' · 图 '+(i+1)
    })))??[]
    vision.value?.open(items.find(item=>item.url===group.url)??{url:group.url,title:'重建图 '+(index+1)},items)
  }
  const pairedCut=computed(()=>job.value?.cuts?.find(c=>c.cut===seamCut.value))
  function download(url:string){return url+(url.includes('?')?'&':'?')+'download=true'}
  function percent(n:number){return (100*n).toFixed(1)+'%'}
  const albums=ref<Album[]>([])
  const opened=ref<Album>()
  const picked=ref<string[]>([])
  const { pieces, marked, remaining, sources } = storeToRefs(useSelectionStore())
  const cleanupDialog=ref<HTMLDialogElement>()
  const history=ref<JobRow[]>([])
  const cleanupIds=ref<string[]>([])
  const confirming=ref(false)
  const loadingHistory=ref(false)
  const cleaning=ref(false)
  const cleanupError=ref('')
  function ended(status:Job['status']){return status==='succeeded'||status==='failed'}
  function size(bytes:number){
    if(bytes<1024)return bytes+' B'
    if(bytes<1024**2)return (bytes/1024).toFixed(1)+' KiB'
    return (bytes/1024**2).toFixed(1)+' MiB'
  }
  function openCleanup(){
    cleanupDialog.value?.showModal()
    void loadHistory()
  }
  async function loadHistory(){
    cleanupIds.value=[];confirming.value=false;cleanupError.value=''
    history.value=[];loadingHistory.value=true
    try{history.value=await api<JobRow[]>('/jobs')}
    catch(e){cleanupError.value=String(e)}
    finally{loadingHistory.value=false}
  }
  async function deleteTasks(){
    cleaning.value=true;cleanupError.value=''
    try{
      const result=await api<{deleted_ids:string[];failed_ids:string[];deleted_count:number;freed_bytes:number}>('/jobs/cleanup',{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids:cleanupIds.value})
      })
      const ids=new Set(result.deleted_ids)
      let cleared=''
      if(job.value && ids.has(job.value.id)){
        job.value=undefined;submitted.value=null;active.value=undefined;focus.value=undefined;zoom.value=undefined
        cleared=' 当前结果已清空，工作台选片已保留。'
      }
      notice.value='已删除 '+result.deleted_count+' 个任务，释放 '+size(result.freed_bytes)+'。'+cleared
        +(result.failed_ids.length?' '+result.failed_ids.length+' 个任务未能清理。':'')
      cleanupDialog.value?.close()
      await loadHistory()
    }catch(e){cleanupError.value=String(e)}
    finally{cleaning.value=false}
  }
  const submitted=ref<Piece[] | null>(null)
  const job=ref<Job>()
  const active=ref<number>()
  const focus=ref<string>()
  const error=ref('')
  const notice=ref('')
  const page=ref('工作台')
  const photo=ref<File>()
  const preview=ref('')
  const count=ref(12)
  const mode=ref<'irregular'|'grid'>('irregular')
  const grid=ref(3)
  const shuffle=ref(true)
  const rotate=ref(true)
  const keep=ref(false)
  const trays=ref<Album[]>([])
  const slicing=ref(false)
  const uploading=ref(false)
  const sending=ref(false)
  const zoom=ref<{url:string}>()
  const viewer=ref<HTMLDialogElement>()
  const scale=ref(1)
  const pan=ref({x:0,y:0})
  function resetView(){
    scale.value=1
    pan.value={x:0,y:0}
  }
  watch(zoom, value=>{
    if(value){resetView();viewer.value?.showModal()}
    else viewer.value?.close()
  })
  function dragPreview(e:PointerEvent){
    if((e.currentTarget as HTMLElement).hasPointerCapture(e.pointerId)){
      pan.value.x+=e.movementX
      pan.value.y+=e.movementY
    }
  }
  const help=ref<HTMLDialogElement>()
  const resultsOpen=ref(false)
  const query=ref('')
  const tileSize=ref(126)
  const selectedCount=computed(()=>picked.value.filter(id=>!pieces.value.some(p=>p.id===id)).length)
  const categories=computed(()=>{
    const matches=(a:Album)=>a.name.toLowerCase().includes(query.value.trim().toLowerCase())
    const builtIn=(a:Album)=>['example','grid','irregular'].includes(a.id)
    return [
      {name:'临时切片托盘',items:trays.value.filter(matches)},
      {name:'内置示例',items:albums.value.filter(a=>builtIn(a)&&matches(a))},
      {name:'我的图库',items:albums.value.filter(a=>!builtIn(a)&&matches(a))}
    ].filter(group=>group.items.length)
  })
  const compared=computed(()=>!!(job.value?.comparison||job.value?.cuts))
  const elapsed=ref(0)
  let timer:number
  watch(sending, running=>{
    clearInterval(timer)
    if(running){
      const start=Date.now()
      elapsed.value=0
      timer=window.setInterval(()=>elapsed.value=Math.floor((Date.now()-start)/1000),1000)
    }
  })
  function windowTop(){window.scrollTo(0,0)}
  function showResults(){
    resultsOpen.value=true
    nextTick(()=>document.querySelector('.results')?.scrollTo(0,0))
    page.value='结果'
    window.scrollTo(0,0)
  }
  async function restore(row:JobRow){
    if(busy.value||restoring.value)return
    restoring.value=true
    await act(async()=>{
      const record=await api<Job>('/jobs/'+row.id)
      const ids=new Set([...(record.comparison??[]),record].flatMap(m=>[
        ...(m.groups??[]).flatMap(g=>g.fragments),...(m.pending??[]).map(p=>p.id)
      ]))
      const known=pieces.value.filter(p=>ids.has(p.id))
      const sets=[...albums.value,...trays.value].filter(a=>[...ids].some(id=>id.startsWith(a.id+':')))
      for(const a of sets){
        const set=await api<Album>('/library/'+encodeURIComponent(a.id))
        known.push(...set.fragments.filter(p=>ids.has(p.id)))
      }
      historyView.value=true
      job.value=record
      submitted.value=[...new Map(known.map(p=>[p.id,p])).values()]
      if(!pieces.value.length && !record.cuts && submitted.value.length===ids.size){
        pieces.value=[...submitted.value]
      }
      active.value=undefined
      focus.value=undefined
      comparisonTab.value = record.recommended || record.comparison?.[0]?.method || 'pixel'
      await router.push({ name: compared.value && record.recommended === undefined ? 'comparison' : 'reconstruction' })
      showResults()
    })
    restoring.value=false
  }
  const restoring=ref(false)
  const historyView=ref(false)
  function drop(e:DragEvent){
    const id=e.dataTransfer?.getData('application/x-fragment')
    const fragment=opened.value?.fragments.find(p=>p.id===id)
    if(fragment)insert([fragment])
    else if(e.dataTransfer?.files.length&&!uploading.value)void uploadFiles(Array.from(e.dataTransfer.files))
  }
  let hold:number
  let held=false
  function endHold(){clearTimeout(hold)}
  function startHold(e:PointerEvent,id:string){
    held=false
    if(e.pointerType==='touch')hold=window.setTimeout(()=>{
      held=true
      if(!marked.value.includes(id))marked.value.push(id)
    },500)
  }
  function clickPiece(p:Piece){
    if(held){held=false;return}
    if(marked.value.length){
      marked.value=marked.value.includes(p.id)?marked.value.filter(id=>id!==p.id):[...marked.value,p.id]
    }else if(job.value?.groups?.some(g=>g.fragments.includes(p.id))||job.value?.pending?.some(x=>x.id===p.id)){
      resultsOpen.value=true
      pieceSelect(p.id)
    }else zoom.value=p
  }
  const marquee=ref<{x:number;y:number;w:number;h:number}>()
  function startBox(e:PointerEvent){
    if(e.pointerType!=='mouse'||e.button!==0||e.target!==e.currentTarget)return
    const grid=e.currentTarget as HTMLElement
    grid.setPointerCapture(e.pointerId)
    const bounds=grid.getBoundingClientRect()
    grid.onpointermove=move=>{
      const x=Math.min(e.clientX,move.clientX),y=Math.min(e.clientY,move.clientY)
      const w=Math.abs(move.clientX-e.clientX),h=Math.abs(move.clientY-e.clientY)
      marquee.value={x:x-bounds.left,y:y-bounds.top,w,h}
      marked.value=Array.from(grid.querySelectorAll<HTMLElement>('.tile')).filter(tile=>{
        const r=tile.getBoundingClientRect()
        return r.left<x+w&&r.right>x&&r.top<y+h&&r.bottom>y
      }).map(tile=>tile.dataset.fragment!)
    }
    grid.onlostpointercapture=()=>{grid.onpointermove=null;marquee.value=undefined}
  }
  const busy=computed(()=>sending.value || ['queued','running'].includes(job.value?.status ?? ''))
  const changed=computed(()=>{
    const snapshot=submitted.value
    if(!job.value || job.value.kind==='paired' || snapshot===null)return false
    return pieces.value.length!==snapshot.length || pieces.value.some((p,i)=>p.id!==snapshot[i]?.id)
  })
  const activeGroup=computed(()=>job.value?.groups?.find(g=>g.id===active.value))
  const labels={queued:'排队中',running:'重建中',succeeded:'已完成',failed:'失败'}
  const reasons:Record<string,string>={'insufficient fusion evidence':'融合证据不足','insufficient grid evidence':'网格证据不足','too few pieces':'片数不足','weak seam support':'接缝证据不足','insufficient estimated coverage':'估计覆盖率不足'}
  let stopped=false
  async function act(fn:()=>Promise<void>){
    error.value='';notice.value=''
    try{await fn()}catch(e){error.value=e instanceof Error?e.message:String(e)}
  }
  async function refresh(){
    const [library, temporary]=await Promise.all([api<Album[]>('/library'),api<Album[]>('/trays')])
    albums.value=library;trays.value=temporary
  }
  async function open(id:string){
    await act(async()=>{opened.value=await api<Album>('/library/'+encodeURIComponent(id));picked.value=[];await nextTick();document.querySelector('.picker')?.scrollIntoView({block:'nearest'})})
  }
  function insert(selected:Piece[]){
    error.value=''
    const ids=new Set(pieces.value.map(p=>p.id))
    const additions=[]
    for(const p of selected){
      if(ids.has(p.id))continue
      additions.push(p);ids.add(p.id)
    }
    if(additions.length>remaining.value){
      const excess=additions.length-remaining.value
      error.value='本次实际新增 '+additions.length+' 片，工作台还可加入 '+remaining.value+' 片。请少选 '+excess+' 片或移除 '+excess+' 片。'
      return false
    }
    pieces.value.push(...additions)
    return true
  }
  function addPicked(){
    if(opened.value && insert(opened.value.fragments.filter(p=>picked.value.includes(p.id)))){
      picked.value=[]
      page.value='工作台'
      windowTop()
    }
  }
  async function example(){
    await act(async()=>{const set=await api<Album>('/library/example');if(insert(set.fragments))page.value='工作台'})
  }
  async function takePhoto(file:File){
    if(preview.value)URL.revokeObjectURL(preview.value)
    photo.value=file
    preview.value=URL.createObjectURL(file)
    await router.push({ name: 'reconstruction' })
    page.value='图库'
  }
  function pickPhoto(e:Event){
    const input=e.target as HTMLInputElement
    if(preview.value)URL.revokeObjectURL(preview.value)
    photo.value=input.files?.[0];preview.value=photo.value?URL.createObjectURL(photo.value):''
    input.value=''
  }
  async function slice(){
    if(!photo.value)return
    const data=new FormData()
    data.append('photo',photo.value)
    data.append('count',String(mode.value==='grid'?grid.value**2:count.value))
    if(mode.value==='grid')data.append('grid',String(grid.value))
    data.append('shuffle',String(shuffle.value))
    data.append('rotate',String(rotate.value))
    slicing.value=true
    await act(async()=>{
      opened.value=await api<Album>(keep.value?'/library':'/trays',{method:'POST',body:data})
      picked.value=[];await refresh();notice.value=keep.value?'切片已保存到图库。':'切片已加入临时托盘。'
      URL.revokeObjectURL(preview.value);preview.value='';photo.value=undefined
    })
    slicing.value=false
  }
  async function upload(e:Event){
    const input=e.target as HTMLInputElement
    const files=Array.from(input.files??[]);input.value=''
    await uploadFiles(files)
  }
  async function uploadFiles(files:File[]){
    uploading.value=true
    const failures:string[]=[]
    const uploaded:Piece[]=[]
    for(const file of files){
      const form=new FormData();form.append('file',file)
      try {uploaded.push(await api<Piece>('/uploads',{method:'POST',body:form}))}
      catch(e){failures.push(file.name+'：'+(e instanceof Error?e.message:String(e)))}
    }
    insert(uploaded)
    error.value=[error.value,...failures].filter(Boolean).join('；')
    uploading.value=false
  }
  async function reconstruct(){
    if(busy.value||!pieces.value.length)return
    sending.value=true
    const snapshot=[...pieces.value]
    const onlyCE=ceOnly.value
    await act(async()=>{
      if(onlyCE) await requireCeSupport()
      const scope=onlyCE ? {ce_only:true} : {compare:true,fusion:true,recommend:true}
      job.value=await api<Job>('/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({fragments:snapshot.map(p=>p.id),...scope})})
      historyView.value=false
      submitted.value=snapshot;active.value=undefined;focus.value=undefined;showResults()
      await pollJob()
      comparisonTab.value = job.value?.recommended || job.value?.comparison?.[0]?.method || 'pixel'
    })
    sending.value=false
  }
  async function pollJob(){
    while(!stopped && job.value && (job.value.status==='queued'||job.value.status==='running')){
      await new Promise(resolve=>setTimeout(resolve,600))
      try{job.value=await api<Job>('/jobs/'+job.value.id)}
      catch(e){error.value='暂时无法查询任务，正在重试。';continue}
      error.value=''
    }
  }
  async function paired(){
    if(!photo.value||busy.value||restoring.value)return
    sending.value=true
    const form=new FormData()
    form.append('photo',photo.value)
    form.append('seed',pairedSeed.value);form.append('fusion','true')
    await act(async()=>{
      job.value=await api<Job>('/jobs/paired',{method:'POST',body:form})
      historyView.value=false
      submitted.value=null;active.value=undefined;focus.value=undefined
      showResults();comparisonTab.value='pixel'
      await pollJob()
      if(job.value?.cuts&&route.name === 'reconstruction') await router.push({ name: 'comparison' })
    })
    sending.value=false
  }

  function locatePending(id:string){
    if(!pieces.value.some(p=>p.id===id)){
      const item=piece(id)
      if(item)zoom.value=item
      else error.value='此历史任务的原始碎片已不可用。'
      return
    }
    focus.value=id
    active.value=undefined
    page.value='工作台'
    nextTick(()=>document.querySelector('.tile.focused')?.scrollIntoView({block:'center'}))
  }
  function groupSelect(group:Group){
    active.value=group.id; focus.value=undefined
    if(pieces.value.some(p=>group.fragments.includes(p.id))){
      page.value='工作台'
      nextTick(()=>document.querySelector('.tile.highlight')?.scrollIntoView({block:'nearest'}))
    }else zoom.value=group
  }
  function pieceSelect(id:string){
    focus.value=id
    const group=job.value?.groups?.find(g=>g.fragments.includes(id))
    active.value=group?.id
    if(group){
      page.value='结果'
      setTimeout(()=>document.getElementById('group-'+group.id)?.scrollIntoView({block:'nearest'}),30)
    }else if(job.value?.pending?.some(p=>p.id===id)){
      page.value='结果'
      setTimeout(()=>document.getElementById('pending')?.scrollIntoView({block:'nearest'}),30)
    }
  }
  function name(id:string){const p=piece(id);return p? p.source+' / '+p.name : id}
  function piece(id:string){return job.value?.cuts?.flatMap(c=>c.pieces).find(p=>p.id===id)??submitted.value?.find(p=>p.id===id)}
  onMounted(()=>act(refresh))
  watch(() => route.name, () => {
    for (const dialog of [help, seamDialog, cleanupDialog, viewer]) dialog.value?.close()
  })
  onUnmounted(()=>{stopped=true;clearInterval(timer);clearTimeout(hold);if(preview.value)URL.revokeObjectURL(preview.value)})
  return {
    active, activeGroup, addPicked, albums, analyze,
    busy, cancelSeamRequest, categories, changed, cleaning, cleanupDialog,
    cleanupError, cleanupIds, clickPiece, compared, comparisonTab, confirming,
    count, cutNames, deleteTasks, download, dragPreview, drop,
    elapsed, endHold, ended, error, example, focus,
    grid, groupSelect, help, history, historyView, inspect,
    job, keep, labels, loadHistory, loadSeams,
    loadingHistory, locatePending, marked, marquee, mode, name,
    notice, open, openCleanup, opened, page, paired,
    pairedCut, pairedSeed, pan, pendingMethods, percent, photo,
    pickPhoto, pickZone, picked, piece, pieces, preview,
    query, reasons, ceOnly, reconstruct, remaining, resetView, restore,
    restoring, resultsOpen, rotate, router, scale, schemeNames,
    seamCut, seamDialog, seamError, seamFragments, seamIds, seamLoading,
    seamOptions, seamPiece, seamZone, seamZones, selectedCount, shuffle,
    size, slice, slicing, sources, startBox, startHold,
    submitted, takePhoto, tileSize, trays, upload, uploading,
    viewer, visibleComparisons, windowTop, zoom
  }
}

const key: InjectionKey<ReturnType<typeof createWorkbench>> = Symbol('workbench')

export function provideWorkbench(vision: VisionRef) {
  const session = createWorkbench(vision)
  provide(key, session)
  return session
}

export function useWorkbench() {
  const session = inject(key)
  if (!session) throw new Error('Missing workbench session')
  return session
}
