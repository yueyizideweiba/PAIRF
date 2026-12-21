from fast15 import *
for j,bg in [(2609,'idm'),(2613,'ppo'),(2592,'idm'),(2600,'ppo')]:
 for m in ['tier','solo14','bgtail','noq','shadow']:
    r=trial(j,m,bg)
    old=json.load(open(f'checked15/{j}_{m}_{bg}.json'))
    for key in ['comp','events','v0','delta','changed','goal','hit','road','steps','Q','both','used','n']:
        assert old[key]==r[key],(j,bg,m,key,old[key],r[key])
    print(j,bg,m,'verified',flush=True)
