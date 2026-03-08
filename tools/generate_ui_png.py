from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

W, H = 1200, 700
bg = (246, 251, 251)
card = (255,255,255)
accent1 = (6,182,212)
accent2 = (14,165,163)
muted = (100,116,139)
text = (15,23,36)

img = Image.new('RGB', (W,H), bg)
d = ImageDraw.Draw(img)

# Load a default font
try:
    font_h = ImageFont.truetype('Segoe UI.ttf', 34)
    font_sub = ImageFont.truetype('Segoe UI.ttf', 16)
    font = ImageFont.truetype('Segoe UI.ttf', 18)
except Exception:
    font_h = ImageFont.load_default()
    font_sub = ImageFont.load_default()
    font = ImageFont.load_default()

# Header box
d.rectangle([(30,30),(W-30,110)], fill=card)
d.text((60,45), '🩺  AI Disease Prediction System', fill=text, font=font_h)
d.text((60,84), 'Enter your symptoms to predict possible diseases using Machine Learning', fill=muted, font=font_sub)

# Left panel
left_x = 40
left_y = 130
left_w = 540
left_h = 520
radius = 12
# card background
d.rounded_rectangle([(left_x,left_y),(left_x+left_w,left_y+left_h)], radius=12, fill=card, outline=(230,233,238))
# Symptoms title
d.text((left_x+24,left_y+20), 'Symptoms', fill=text, font=font)

# draw checkboxes in 3 columns
symptoms = ['fever','cough','headache','fatigue','nausea','vomiting','sore_throat','chest_pain','runny_nose','body_pain']
col_w = (left_w - 48) / 3
for i, s in enumerate(symptoms):
    col = i % 3
    row = i // 3
    x = left_x + 24 + col * col_w
    y = left_y + 60 + row * 40
    # checkbox
    d.rectangle([(x,y),(x+18,y+18)], outline=(148,163,184), fill=(255,255,255))
    # label
    d.text((x+28,y), s.replace('_',' ').title(), fill=muted, font=font)

# Predict button
btn_x = left_x + 24
btn_y = left_y + left_h - 80
d.rounded_rectangle([(btn_x,btn_y),(btn_x+220,btn_y+48)], radius=10, fill=accent2)
d.text((btn_x+20,btn_y+12), 'Predict Disease', fill=(255,255,255), font=font)

# Right panel
right_x = left_x + left_w + 24
right_y = left_y
right_w = 560
right_h = 520
d.rounded_rectangle([(right_x,right_y),(right_x+right_w,right_y+right_h)], radius=12, fill=card, outline=(230,233,238))

# Prediction card inside right panel
card_x = right_x + 24
card_y = right_y + 24
card_w = right_w - 48
card_h = 160
d.rounded_rectangle([(card_x,card_y),(card_x+card_w,card_y+card_h)], radius=10, fill=(236,254,255), outline=accent1)
# Prediction card inside right panel
card_x = right_x + 24
card_y = right_y + 24
card_w = right_w - 48
card_h = 160
d.rounded_rectangle([(card_x,card_y),(card_x+card_w,card_y+card_h)], radius=10, fill=(236,254,255), outline=accent1)
# Predicted text
d.text((card_x+16, card_y+18), 'Predicted Disease', fill=muted, font=font)
d.text((card_x+16, card_y+48), 'Flu', fill=(5,150,105), font=font_h)
d.text((card_x+card_w-140, card_y+48), '87.5%', fill=text, font=font)
# progress bar
bar_y = card_y + 100
d.rectangle([(card_x+16, bar_y),(card_x+card_w-16, bar_y+12)], fill=(241,245,249))
d.rectangle([(card_x+16, bar_y),(card_x+16+int((card_w-32)*0.875), bar_y+12)], fill=(5,150,105))

# Probability list
d.text((card_x, card_y+card_h+16), 'Probability distribution', fill=text, font=font)
prob_y = card_y+card_h+46
probs = [('Flu',87.5),('Common Cold',7.5),('COVID-19',3.0),('Food Poisoning',2.0)]
for i,(lab,pct) in enumerate(probs):
    y = prob_y + i*28
    d.text((card_x, y), f'{lab} - {pct:.1f}%', fill=muted, font=font)
    d.rectangle([(card_x+160, y+6),(card_x+160+int( (card_w-200)*(pct/100) ), y+16)], fill=accent1)

# Footer note
d.text((right_x+24, right_y+right_h-40), 'Note: This is a demo UI mockup for README.', fill=muted, font=font_sub)

# Save
out = Path('assets')
out.mkdir(parents=True, exist_ok=True)
img.save(out/'streamlit_ui.png')
print('Wrote', out/'streamlit_ui.png')
