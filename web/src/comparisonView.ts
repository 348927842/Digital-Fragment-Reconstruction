// Match only the viewing angle. The exported reconstruction is never resampled or replaced.
function thumbnail(image: HTMLImageElement) {
  const canvas = document.createElement('canvas')
  const scale = 96 / Math.max(image.naturalWidth, image.naturalHeight)
  canvas.width = Math.max(1, Math.round(image.naturalWidth * scale))
  canvas.height = Math.max(1, Math.round(image.naturalHeight * scale))
  const ctx = canvas.getContext('2d')!
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height)
  return ctx.getImageData(0, 0, canvas.width, canvas.height)
}

export function comparisonView(original: HTMLImageElement, result: HTMLImageElement) {
  const ref = thumbnail(original), img = thumbnail(result)
  const edge: number[][] = [], samples: number[][] = []
  for (let y = 0; y < img.height; y++) {
    let first = img.width, last = -1
    for (let x = 0; x < img.width; x++) {
      const i = (y * img.width + x) * 4
      if (img.data[i+3] < 128) continue
      first = Math.min(first, x)
      last = x
      if (!(x % 2 || y % 2)) samples.push([x+.5, y+.5, i])
    }
    if (last >= 0) edge.push([first,y], [last+1,y], [first,y+1], [last+1,y+1])
  }
  if (!edge.length) throw Error('重建图为空')
  const aspect = original.naturalWidth / original.naturalHeight
  function frame(angle: number) {
    const c = Math.cos(angle*Math.PI/180), s = Math.sin(angle*Math.PI/180)
    let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity
    for (const [x,y] of edge) {
      const u = c*x-s*y, v = s*x+c*y
      left = Math.min(left,u); right = Math.max(right,u)
      top = Math.min(top,v); bottom = Math.max(bottom,v)
    }
    const w = right-left, h = bottom-top
    return {c,s,w,h,cx:(left+right)/2,cy:(top+bottom)/2}
  }
  // Compare visible pixels in a small preview across coarse angles, then refine.
  function distance(angle: number) {
    const {c,s,w,h,cx,cy} = frame(angle)
    let error = 0
    for (const [x,y,i] of samples) {
      const u = Math.floor(((c*x-s*y-cx)/w+.5)*ref.width)
      const v = Math.floor(((s*x+c*y-cy)/h+.5)*ref.height)
      const j = (v*ref.width+u)*4
      for (let k=0;k<3;k++) error += Math.abs(img.data[i+k]-ref.data[j+k])
    }
    return error / Math.max(1, samples.length*3) + 20*Math.abs(Math.log(w/h/aspect))
  }
  let best = 0, min = Infinity
  function tryAngle(angle: number) {
    const cost = distance(angle)
    if (cost < min) {best = angle; min = cost}
  }
  for (let a=-180;a<180;a+=5) tryAngle(a)
  const coarse = best
  for (let a=coarse-4;a<=coarse+4;a++) tryAngle(a)
  return {
    angle: (best+540)%360-180,
    viewBox(angle: number) {
      const {w,h,cx,cy} = frame(angle)
      const width = Math.max(w,h*aspect), height = width/aspect
      return [cx-width/2,cy-height/2,width,height].join(' ')
    },
    width:img.width, height:img.height
  }
}
