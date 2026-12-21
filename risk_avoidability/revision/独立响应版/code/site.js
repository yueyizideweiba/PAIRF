process.env.D=process.env.D||require('path').resolve(__dirname,'..')
const {chromium}=require('playwright-core'),pack=require('@sparticuz/chromium'),{pathToFileURL}=require('url')
;(async()=>{
let browser=await chromium.launch({executablePath:await pack.executablePath(),args:pack.args,headless:true})
try{
for(const width of [1360,390]){
const p=await browser.newPage({viewport:{width,height:910}}),errors=[];
p.on('pageerror',e=>errors.push(String(e)))
await p.goto(pathToFileURL(process.env.D+'/index.html').href)
let view=await p.evaluate(()=>({w:document.documentElement.scrollWidth,videos:document.querySelectorAll('video').length,codec:document.querySelector('video').canPlayType('video/mp4; codecs="avc1.42E01E"')}))
if(view.w!==width||view.videos!==8)throw Error(JSON.stringify(view))
await p.screenshot({path:require('path').join(require('os').tmpdir(),'pairf-home-'+width+'.jpg')})
if(view.codec){await p.click('button[data-t="11.25"]');await p.waitForFunction(()=>Math.abs(document.querySelector('video').currentTime-11.25)<.1)}
console.log(view,errors)

}
}finally{await browser.close()}
})()
