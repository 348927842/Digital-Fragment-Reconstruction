// Older servers silently ignore ce_only and launch all four methods.
export async function requireCeSupport(){
  const response=await fetch('/openapi.json',{cache:'no-store'})
  const schema=response.ok ? await response.json().catch(()=>null) : null
  if(schema?.components?.schemas?.Submission?.properties?.ce_only?.type!=='boolean'){
    throw Error('当前服务无法确认支持仅运行 C、E，已取消提交。请使用新版工作台或重启后端。')
  }
}

export async function api<T>(url:string,options?:RequestInit):Promise<T>{
  const r=await fetch('/api'+url,options)
  if(!r.ok){
    const data=await r.json().catch(()=>({}))
    throw Error(typeof data.detail==='string'?data.detail:r.status===422?'请选择 1 至 64 张碎片。':`请求失败（${r.status}）`)
  }
  return r.json()
}
