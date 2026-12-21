from playwright.sync_api import sync_playwright
from pathlib import Path
import os,json
home=Path(os.environ.get('SITE13',str(Path(__file__).parent/'web')))
out={}
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('CHROMIUM',p.chromium.executable_path),args=['--no-sandbox','--disable-dev-shm-usage'],headless=True)
 for width,height in [(1440,950),(390,844)]:
    pg=b.new_page(viewport=dict(width=width,height=height))
    errors=[]
    pg.on("pageerror",lambda err:errors.append(str(err)))
    pg.goto((home/'index.html').as_uri())
    out[width]=[]
    for j in range(3):
        pg.locator('nav button').nth(j).click()
        pg.wait_for_function("video.currentTime>0.08 && !video.paused",timeout=7000)
        pg.locator('#play').click()
        pg.wait_for_function('video.paused')
        pg.select_option('#speed','2')
        pg.evaluate("seek(12)")
        for k,idx in enumerate([[21186,21232,21272],[6736,6750,6808],[7550,7606,7622]][j]):
            pg.locator('#events button').nth(k).click()
            pg.wait_for_function("!video.seeking && video.readyState>=2")
            assert str(idx) in pg.inner_text('#stamp')
            if width==1440 and j==0 and k==1 and os.getenv('SHOT13'):pg.screenshot(path=os.getenv('SHOT13'),full_page=True)
        pg.locator('#prev').click()
        assert str(idx-1) in pg.inner_text('#stamp')
        pg.locator('#next').click()
        assert str(idx) in pg.inner_text('#stamp')
        assert pg.evaluate("video.playbackRate===2 && video.videoWidth===1600 && document.documentElement.scrollWidth <= innerWidth")
        for path in pg.locator('a').evaluate_all('(xs)=>xs.map(x=>x.getAttribute("href"))'):
            assert (home/path).is_file(),path
        out[width].append(pg.evaluate("video.duration"))
    assert not errors,errors
    pg.close()
 b.close()
print(json.dumps(out))

