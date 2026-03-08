from pathlib import Path
import sys

try:
    import cairosvg
except Exception as e:
    print('cairosvg not installed')
    raise

svg_path = Path('assets/streamlit_ui.svg')
png_path = Path('assets/streamlit_ui.png')
if not svg_path.exists():
    print('SVG not found:', svg_path)
    sys.exit(1)

cairosvg.svg2png(url=str(svg_path), write_to=str(png_path))
print('Wrote PNG to', png_path)
