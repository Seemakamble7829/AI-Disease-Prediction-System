import pickle
import os

p = os.path.join('saved_model','model.pkl')
with open(p,'rb') as f:
    data = pickle.load(f)
print('Saved keys:', list(data.keys()))
print('Features:', data.get('features'))
le = data.get('label_encoder')
if le is not None:
    print('Label classes:', list(le.classes_))
model = data.get('model')
if hasattr(model,'predict'):
    print('Model type:', type(model))
    try:
        print('Sample predict_proba() available:', hasattr(model, 'predict_proba'))
    except Exception as e:
        print('predict_proba check error:', e)
else:
    print('Saved model object not loadable')
