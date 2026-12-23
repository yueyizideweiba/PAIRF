const el=id=>document.getElementById(id)
const choice=id=>el(id).selectedIndex
const page=el('panel'),c=page.getContext('2d')
const ink='#182d43',muted='#415869',green='#05685e',red='#ac4828',gold='#ffdb84'
const art=['white','gold','blue'].map(x=>{const img=new Image();img.src='assets/'+x+'.png';return img})
const names={8676:'拥堵跟车，前车停止后自车仍加速',8657:'前车减速后在本车道内停车',8469:'信号灯前起步后前车再次停车'}
el('videos').innerHTML=[8676,8657,8469].map(e=>'<article><video controls preload="none" playsinline poster="event'+e+'.png" src="event'+e+'.mp4"></video><p><b>'+e+'</b>　'+names[e]+'</p><a href="event'+e+'.mp4">MP4</a><a href="event'+e+'.gif">GIF</a><a href="event'+e+'.png">末帧</a></article>').join('')
function decode(source,label){
 let vals=new Array(9).fill(0)
 const frames=source.data.map(row=>row.map((d,j)=>{vals[j]+=d;return vals[j]/1000}))
 return {...source,label,frames}
}
function write(line,x,y,size=17,color=ink,align='left',w=500){
 c.fillStyle=color;c.textAlign=align;c.font=w+' '+size+'px SimSun,"Songti SC",serif';c.textBaseline='middle';c.fillText(line,x,y)
}
function box(x,y,w,h,fill){c.fillStyle=fill;c.fillRect(x,y,w,h)}
let rows=[],maximum=0,frontEnd=0,now=0,run=false,then,tab=0,scale=0,left=0
const unit=x=>x.toFixed(2)+' m'
const vehCode={8676:'172',8657:'7',8469:'20'}
const num=x=>x.toFixed(1)+' s'
const dist=x=>x>0?unit(x):'投影交叠'
const loc=x=>left+x*scale
function car(k,pos,y){
 let img=art[k],px=loc(pos)
 if(!img.complete||!img.naturalWidth)return
 let w=scale*4.6,h=w*img.height/img.width
 c.save();c.translate(px,y);c.scale(-1,1);c.drawImage(img,-w/2,-h/2,w,h);c.restore()
}
function draw(){
 c.setTransform(2,0,0,2,0,0)
 box(0,0,1120,377,'white')
 let tick=Math.floor(now*10+1e-5)
 const after=tick>frontEnd
 el('status').textContent=after?'前车停止后外推':'前车轨迹重建阶段'
 el('clock').textContent=now.toFixed(2)+' s'
 el('time').value=now
 for(let j=0;j<2;j++){
  let row=rows[j],n=row.frames.length-1,k=Math.min(tick,n),stop=tick>=n&&row.overlap
  const z=Math.max(0,Math.min(1,10*now-k))
  const [xe,xf,xr,ve,vr,ae,ar,gf,gr]=row.frames[k].map((u,i)=>u+z*(row.frames[Math.min(k+1,n)][i]-u))
  let top=j*165
  write(row.label,5,top+20,19,ink,'left',600)
  write(stop?(row.overlap==='EF'?'自车与前车':'后车与自车')+'交叠，停止于 '+num(n/10):'自车 '+ve.toFixed(2)+' m/s   后车 '+vr.toFixed(2)+' m/s',
        541,top+20,16,stop?red:muted,'center')
  write('前距 '+dist(gf)+'    后距 '+dist(gr),1113,top+20,17,stop?red:green,'right',600)
  box(4,top+39,1110,117,'#394650')
  for(let y of [top+43,top+151])box(4,y,1110,1,'#97adb6')
  for(let i=-20;i<27;i+=3){
   let x=loc(i)
   if (x>4&&x<1072)box(x,top+143,31,1.7,'#9eacb0')
  }
  let y=top+104
  car(0,xr-6.9,y);car(1,xe-2.3,y);car(2,xf+2.3,y)
  write('模拟后车',loc(xr-6.9),top+57,16,'#fff','center')
  write('自车 E',loc(xe-2.3),top+57,16,gold,'center',600)
  write('前车 '+vehCode[el('event').value],loc(xf+2.3),top+57,16,'#fff','center')
  if(ar<-.1)box(loc(xr-9.2)-2,y-13,4,26,'#ff7459')
  if(ae<-.1)box(loc(xe-4.6)-2,y-13,4,26,'#ff7459')
  if(stop)box(loc(row.overlap==='EF'?xf:xr)-1.7,y-28,3.4,56,'#ff7352')
  if(!stop){
   if(ar<-.1)write('制动',loc(xr-6.9),y,15,'#7e2003','center',600)
   if(ae<-.1)write('制动',loc(xe-2.3),y,15,'#641f0f','center',600)
  }
  if(!stop&&row.aeb>=0&&k>=row.aeb)write('后车已触发急刹',13,top+126,14,'#fff')
 }
 let y=343,tx=x=>53+x/maximum*1000,split=tx(frontEnd/10)
 box(53,y,1000,4,'#d8dedf')
 box(53,y,split-53,4,'#69818b')
 box(53,y,1000*now/maximum,4,green)
 box(split-1,y-6,2,16,red)
 c.beginPath();c.arc(tx(now),y+2,6,0,Math.PI*2);c.fillStyle=green;c.fill()
 write('0 s',3,y+2,15,muted)
 write(num(maximum),1115,y+2,15,muted,'right')
 write('记录末端 '+num(frontEnd/10),split,366,15,red,'center')
 write('之后为模拟外推',split+165,366,15,muted,'center')
}
function change(){
 const e=el('event').value,idx=(((choice('law')*3+choice('lag'))*2+choice('head'))*2+choice('max'))*2+choice('two')
 const delay=el('longer').checked?11:7,guard=+el('assist').checked
 let key=(m,b)=>cases[[e,idx,m,delay,b].join('.')]
 rows=tab?[decode(key('pairf',guard),'原始自车策略'),decode(key('recover',guard),'附加停车余量检查')]:
          [decode(key('pairf',0),'后车独立跟驰'),decode(key('pairf',1),'后车跟驰与独立急刹')]
 let xs=rows.flatMap(r=>r.frames.map(w=>w[2]-9.2)),xf=rows.flatMap(r=>r.frames.map(w=>w[1]+4.6))
 scale=Math.min(28,1050/(Math.max(...xf)-Math.min(...xs)))
 left=557-(Math.min(...xs)+Math.max(...xf))*.5*scale
 maximum=(Math.max(...rows.map(r=>r.frames.length))-1)/10
 frontEnd=rows[0].end
 el('time').max=maximum
 el('assist').disabled=!tab
 el('assist').parentElement.style.display=tab?'block':'none'
 el('aeb').setAttribute('aria-pressed',String(!tab));el('recover').setAttribute('aria-pressed',String(!!tab))
 const sentence=r=>'<b>'+r.label+'</b>　'+(r.overlap?(r.overlap==='EF'?'前向':'后向')+'交叠，发生于 '+num((r.frames.length-1)/10)+'。':'整个窗口未交叠。')+
        '最小前距 '+unit(Math.min(...r.frames.map(x=>x[7])))+'，后距 '+unit(Math.min(...r.frames.map(x=>x[8])))+'。'+
        (r.aeb>=0?'后车在 '+num(r.aeb/10)+' 触发自主急刹。':'')
 el('effect').innerHTML=sentence(rows[0]);el('note').innerHTML=sentence(rows[1])
 now=0;play(true);draw()
}
function play(value){run=value;then=performance.now();el('play').textContent=run?'暂停':'播放'}
function update(ms){
 if(run){
  now=Math.min(maximum,now+Math.max(0,ms-then)/1000)
  if(now>=maximum)play(false)
  draw()
 }
 then=ms;requestAnimationFrame(update)
}
document.querySelectorAll('select,input[type=checkbox]').forEach(elm=>elm.onchange=change)
el('play').onclick=()=>{if(now>=maximum)now=0;play(!run)}
el('restart').onclick=()=>{now=0;play(true)}
el('time').oninput=()=>{play(false);now=Number(el('time').value);draw()}
el('aeb').onclick=()=>{tab=0;change()}
el('recover').onclick=()=>{tab=1;change()}
change();requestAnimationFrame(update)
