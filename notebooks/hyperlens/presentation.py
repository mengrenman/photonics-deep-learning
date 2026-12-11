"""Consistent scientific figures and execution records for NB05 onward."""
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import scipy
import matplotlib.pyplot as plt
from IPython.display import Image, display

COLORS = ['#2166ac','#d66a3b','#178578','#8056a5','#b28a27','#bb526d']


class NotebookRecord:
    def __init__(self, number):
        self.number = f'{number:02d}'
        self.root = Path.cwd()
        self.checks, self.figures = [], []
        for directory in ('figures','results'):
            (self.root/directory).mkdir(exist_ok=True)
        plt.rcParams.update({'figure.dpi':110,'savefig.dpi':170,'font.size':10.5,
            'axes.titlesize':12,'figure.constrained_layout.use':True,
            'figure.facecolor':'#fbfaf7','axes.facecolor':'#fbfaf7',
            'savefig.facecolor':'#fbfaf7','text.color':'#253444',
            'axes.labelcolor':'#253444','axes.spines.top':False,
            'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,
            'legend.frameon':False,'axes.prop_cycle':plt.cycler(color=COLORS)})
        plt.ioff()

    def check(self, name, error, tolerance):
        value=float(np.max(np.abs(error)))
        passed=bool(np.isfinite(value) and value <= tolerance)
        self.checks.append(dict(name=name,error=value,tolerance=tolerance,passed=passed))
        print(f"{'PASS' if passed else 'FAIL'} {name}: {value:.4e} <= {tolerance:.4e}")
        if not passed: raise AssertionError(name)

    def figure(self, fig, name, alt):
        for ext in ('png','svg'):
            path=self.root/'figures'/f'{self.number}_{name}.{ext}'
            fig.savefig(path)
            if ext=='svg':
                path.write_text('\n'.join(s.rstrip() for s in path.read_text().splitlines())+'\n')
            self.figures.append(str(path.relative_to(self.root)))
        plt.close(fig)
        display(Image(filename=str(self.root/'figures'/f'{self.number}_{name}.png')),
                metadata={'image/png':{'alt':alt},'alt':alt})

    def finish(self, metrics, arrays, sources):
        paths=[f'_build/nb{self.number}.py','presentation.py','EXPERIMENT_CONTRACT.md',*sources]
        hashes={p:hashlib.sha256((self.root/p).read_bytes()).hexdigest() for p in paths}
        summary=dict(notebook=int(self.number),checks=self.checks,figures=self.figures,
                     metrics=metrics,source_sha256=hashes,
                     versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
        (self.root/'results'/f'nb{self.number}_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        np.savez_compressed(self.root/'results'/f'nb{self.number}_fields.npz',**arrays)
        print(f'{len(self.checks)} checks; {len(self.figures)//2} figures; numerical arrays and provenance saved.')
