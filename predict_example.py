import pickle, os
import numpy as np
p = os.path.join('saved_model','model.pkl')
with open(p,'rb') as f:
    data = pickle.load(f)
model = data['model']
le = data['label_encoder']
features = data['features']
# Example: Vomiting + Body Pain
sample = {f:0 for f in features}
sample['vomiting']=1
sample['body_pain']=1
x = np.array([sample[f] for f in features]).reshape(1,-1)
probs = model.predict_proba(x)[0]
classes = le.inverse_transform(np.arange(len(probs)))
pairs = list(zip(classes, probs))
pairs.sort(key=lambda x: x[1], reverse=True)
print('Input:', sample)
print('Top predictions:')
for lbl, p in pairs[:5]:
    print(f'{lbl}: {p*100:.1f}%')
