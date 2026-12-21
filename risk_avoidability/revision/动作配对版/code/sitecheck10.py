from playwright.sync_api import sync_playwright
from pathlib import Path
import os,json
home=Path(os.environ.get('SITE10',str(Path(__file__).parent/'web')))
out={}
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('CHROMIUM',p.chromium.executable_path),args=['--no-sandbox','--disable-dev-shm-usage'],headless=True)
 for width,height in [(1440,950),(390,844)]:
    pg=b.new_page(viewport=dict(width=width,height=height))
    errors=[]
    pg.on("pageerror",lambda err:errors.append(str(err)))
    pg.goto((home/'index.html').as_uri())
    print(pg.evaluate('video.canPlayType("video/mp4")'),pg.evaluate('video.error&&video.error.message'),flush=True)
    for j in range(6):
        pg.locator('nav button').nth(j).click()
        pg.wait_for_function("video.currentTime>0.08 && !video.paused",timeout=5000)
        pg.locator('#play').click()
        pg.wait_for_function('video.paused')
        pg.select_option('#speed','2')
        pg.evaluate('seek.value=530;seek.dispatchEvent(new Event("input"))')
        pg.wait_for_function("video.readyState>=2 && !video.seeking")
        assert pg.evaluate('video.playbackRate')==2 and abs(pg.evaluate('video.currentTime/video.duration')-.53)<.01
        assert pg.evaluate('document.body.scrollWidth')<=width
        if j==0:pg.screenshot(path='/tmp/page10_%s.png'%width,full_page=True)
        out[width,j]=pg.evaluate('video.duration')
        pg.locator('#reset').click()
        pg.wait_for_function('!video.paused&&video.currentTime<1')
    assert not errors,errors
    pg.close()
 pg=b.new_page(reduced_motion='reduce')
 pg.goto((home/'index.html').as_uri());assert pg.evaluate('video.paused')
 print(out,flush=True)
 b.close()
