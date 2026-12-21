import os, zipfile
root = r'F:\StudyFile\research\risk_avoidability'
paper = os.path.join(root, 'docs', 'paper')
out = os.path.join(paper, 'v1_figure_sources.zip')
checks = []
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for sub in ('figures', 'drawio'):
        d = os.path.join(paper, sub)
        for n in sorted(os.listdir(d)):
            p = os.path.join(d, n)
            if os.path.isfile(p):
                arc = sub + '/' + n
                z.write(p, arc)
                checks.append(arc)
    for n in ['plot_v1_revision_figures.py', 'prepare_v1_figure_assets.py',
              'build_drawio_sources.py', 'update_v1_docx_figures.py',
              'make_figure_overview.py']:
        p = os.path.join(root, 'tools', n)
        z.write(p, 'tools/' + n)
        checks.append('tools/' + n)
    z.write(os.path.join(paper, 'v1_revision_notes.md'), 'v1_revision_notes.md')
print('wrote', out, os.path.getsize(out), 'entries', len(checks))
