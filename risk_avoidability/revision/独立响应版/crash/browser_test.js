const {chromium}=require('playwright-core'),pack=require('@sparticuz/chromium'),{pathToFileURL}=require('url')
;(async()=>{let browser=await chromium.launch({executablePath:await pack.executablePath(),args:pack.args,headless:true})
try {
let page=await browser.newPage({viewport:{width:1350,height:934}}),errs=[]
page.on('pageerror',error=>errs.push(String(error)))
await page.goto(pathToFileURL(__dirname+'/index.html').href)
await page.evaluate(()=>{play(false);now=5.1;draw()})
if(process.env.CAPTURE)await page.screenshot({path:process.env.CAPTURE})
await page.click('#recover')
await page.click('#longer')
await page.click('#assist')
console.log(await page.evaluate(()=>[el('effect').innerText,el('note').innerText,Object.keys(cases).length]))
console.log(await page.evaluate(()=>{
let count=0
for(let e of [8676,8469,8657])for(let law=0;law<2;law++)for(let lag=0;lag<3;lag++)for(let head=0;head<2;head++)for(let limit=0;limit<2;limit++)for(let two=0;two<2;two++){
el('event').value=e;el('law').selectedIndex=law;el('lag').selectedIndex=lag;el('head').selectedIndex=head;el('max').selectedIndex=limit;el('two').selectedIndex=two
for(let i=0;i<2;i++)for(let j=0;j<2;j++)for(let k=0;k<=j;k++){
tab=j;el('longer').checked=!!i;el('assist').checked=!!k;change();play(false);now=maximum;draw()
if(!isFinite(scale)||rows.some(x=>x.frames.some(y=>!y.every(Number.isFinite))))throw Error('invalid replay')
count++
}
}
return count
}))
await page.setViewportSize({width:380,height:850})
console.log(await page.evaluate(()=>[document.body.scrollWidth,window.innerWidth]))
if(errs.length)throw Error(errs)
}finally{await browser.close()}})()
