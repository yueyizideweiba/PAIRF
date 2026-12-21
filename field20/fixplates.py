from pathlib import Path
p=Path('plates5.py')
s=p.read_text().replace('center=[63,-26.5]','center=[61,-27.8]').replace('r=14.5','r=16.2 if j==0 else 14.5').replace("for n,col,lin in [(0,ego",'''for future in c.pred[i][0][:8]:
                    u.plot(*np.vstack((c.cur[i].position,future)).T,lw=.7,alpha=.53,color='#acf875',zorder=4)
                for n,col,lin in [(0,ego''').replace('(-36,-6 if j==0 else 25)','(-36,-6) if j==0 else (31,28)').replace("('制动并转向',cyan,'--')","('制动并转向',cyan,'--')").replace("u.text(.03,.94,'加权值'","u.text(.03,.94,'风险场暴露值'").replace('(-10,22) if k!=19 else (9,19)','(12,21) if k!=19 else (27,19)').replace("        note(a,.046,.91,",'''        if len(h):
            from shapely.geometry import Polygon as Shape
            def box5(u,p,y):
                w,_,l=c.cur[u].dimensions
                return Shape(corners(p,y,w,l))
            sec=box5(c.e,loc,c.yaw[j,k,t]).intersection(box5(i,p,c.gt[i][t,2]))
            assert not sec.is_empty
            a.scatter(*sec.centroid.coords[0],s=39,ec='white',fc='#e24326',lw=.9,zorder=27)
        note(a,.046,.91,''').replace('4.25','4.54').replace('2.2,foreground','1.6,foreground')
p.write_text(s)
