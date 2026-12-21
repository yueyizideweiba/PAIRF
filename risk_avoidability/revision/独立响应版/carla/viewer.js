const {chromium}=require('playwright-core'), pack=require('@sparticuz/chromium'), {pathToFileURL}=require('url'), fs=require('fs'),assert=require('assert');
(async()=>{
 const browser=await chromium.launch({executablePath:await pack.executablePath(),args:pack.args,headless:true});
 try{
 const page=await browser.newPage({viewport:{width:1350,height:820}});
 await page.goto(pathToFileURL(process.cwd()+'/index.html').href);
 for (const id of ['left','occluded','merge']) {
   const media=page.locator('#'+id+' video').first();
   const kind=await media.evaluate(el=>el.canPlayType('video/mp4; codecs="avc1.42E01E"'));
   console.log(id,'codec',kind);
   if(kind){
    await page.locator('#'+id+' button[data-time]').first().click();
    await page.waitForTimeout(500);
    const stamp=await media.evaluate(el=>[el.currentTime,el.duration,el.readyState]);
    console.log(id,stamp);
    assert(stamp[0]>0&&stamp[1]>17);
    await page.locator('#'+id+' summary').click();
    await page.locator('#'+id+' button[data-op="play"]').click();
    await page.waitForTimeout(450);
    const s=await page.locator('#'+id+' details video').evaluateAll(list=>list.map(el=>el.currentTime));
    console.log(id,'paired',s);
    assert(s[0]>0&&s[1]>0&&Math.abs(s[1]-s[0])<.11);
    await page.locator('#'+id+' button[data-op="stop"]').click();
   }
 }
 for (const width of [390,1200]){
   await page.setViewportSize({width,height:860});
   const diff=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
   console.log(width,'overflow',diff);assert(diff<=1);
 }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)})
