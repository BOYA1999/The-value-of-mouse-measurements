from pathlib import Path
import importlib.util
import sys
from io import BytesIO
from PIL import Image
import argparse

parser = argparse.ArgumentParser(description='Render JPA Figure 2 without clipped panel labels from unchanged analysis tables.')
parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument('--output', type=Path, default=Path('figure2_submission'))
args = parser.parse_args()
ROOT = args.project.resolve()
QA = args.output.resolve()
QA.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'figures'))
spec = importlib.util.spec_from_file_location('paired_figures', ROOT / 'figures/plot_results.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def revised_export(fig, manuscript_stem, submission_name):
    # Keep all input data, encodings and estimates; set panel letters explicitly
    # in axes coordinates so title placement cannot clip them at the canvas edge.
    fig.subplots_adjust(left=.165, right=.978, bottom=.107, top=.945,
                        wspace=.69, hspace=.76)
    for ax, letter in zip(fig.axes, 'ABCDEF'):
        ax.set_title('', loc='left')
        ax.text(0, 1.025, f'({letter})', transform=ax.transAxes,
                fontsize=10.5, fontweight='bold', ha='left', va='bottom', clip_on=False)
    fig.savefig(QA / 'Figure2_layout_fixed.pdf', facecolor='white')
    fig.savefig(QA / 'Figure2_layout_fixed.png', dpi=320, facecolor='white')
    with BytesIO() as stream:
        fig.savefig(stream, format='png', dpi=600, facecolor='white')
        stream.seek(0)
        with Image.open(stream) as im:
            im.convert('RGB').save(QA / 'Figure2_layout_fixed.tif', dpi=(600,600), compression='tiff_lzw')
    print('Recreated Figure 2 from unchanged source tables.')

mod.export = revised_export
mod.figure_two()
