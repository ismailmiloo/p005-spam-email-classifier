"""P005: trained multinomial naive Bayes, entirely offline and standard-library."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re


def tokenize(text):
    return re.findall(r'[a-z]+',text.lower())


def validate_rows(rows):
    if not isinstance(rows,list) or not rows:
        raise ValueError('nonempty labelled rows required')
    if any(not isinstance(r,dict) or not isinstance(r.get('id'),str) or not r['id'] or r.get('label') not in ('ham','spam') or not isinstance(r.get('text'),str) or not tokenize(r['text']) for r in rows):
        raise ValueError('id, ham/spam label and nonempty text required')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('duplicate row IDs')


def train(rows):
    validate_rows(rows)
    if {r['label'] for r in rows} != {'ham','spam'}:
        raise ValueError('both training classes required')
    counts={label:Counter() for label in ('ham','spam')}
    documents=Counter()
    for row in rows:
        label=row['label']; documents[label]+=1
        counts[label].update(tokenize(row['text']))
    vocabulary=sorted(set().union(*counts.values()))
    return {'algorithm':'multinomial-naive-bayes-laplace-1','vocabulary':vocabulary,
            'log_prior':{label:math.log(documents[label]/len(rows)) for label in counts},
            'log_likelihood':{label:{t:math.log((counts[label][t]+1)/(sum(counts[label].values())+len(vocabulary))) for t in vocabulary} for label in counts},
            'train_ids':[r['id'] for r in rows],
            'training_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()}


def predict(model,text):
    if not isinstance(text,str) or not text.strip() or len(text)>20000:
        raise ValueError('text must contain 1..20000 characters')
    words=Counter(tokenize(text)); known=set(words)&set(model['vocabulary'])
    scores={label:prior+sum(words[t]*model['log_likelihood'][label][t] for t in known) for label,prior in model['log_prior'].items()}
    offset=max(scores.values()); values={k:math.exp(v-offset) for k,v in scores.items()}
    probabilities={k:v/sum(values.values()) for k,v in values.items()}
    winner=max(probabilities,key=probabilities.get)
    return {'label':winner if known else 'review','probabilities':probabilities,'known_tokens':len(known),
            'token_evidence':{t:model['log_likelihood']['spam'][t]-model['log_likelihood']['ham'][t] for t in sorted(known)},
            'scope':'Synthetic educational classification; no real mailbox action.'}


def evaluate(model,rows):
    validate_rows(rows)
    if set(model['train_ids']) & {r['id'] for r in rows}:
        raise ValueError('training/holdout ID overlap')
    confusion={a:{b:0 for b in ('ham','spam','review')} for a in ('ham','spam')}
    predictions=[]
    for row in rows:
        label=predict(model,row['text'])['label']
        confusion[row['label']][label]+=1
        predictions.append({'id':row['id'],'expected':row['label'],'predicted':label})
    f1=[]
    for label in ('ham','spam'):
        tp=confusion[label][label]; fp=sum(confusion[x][label] for x in confusion if x!=label); fn=sum(confusion[label][x] for x in confusion if x!=label)
        f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return {'macro_f1':sum(f1)/2,'false_positives':confusion['ham']['spam'],
            'false_positive_rate':confusion['ham']['spam']/sum(confusion['ham'].values()) if sum(confusion['ham'].values()) else None,
            'coverage':sum(r['predicted']!='review' for r in predictions)/len(predictions),
            'confusion_matrix':confusion,'predictions':predictions,'test_ids':[r['id'] for r in rows]}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('command',choices=['train','predict','evaluate']); p.add_argument('--fixture',type=Path,default=Path(__file__).with_name('mail-fixture.json')); p.add_argument('--model',type=Path); p.add_argument('--text')
    a=p.parse_args()
    if a.command=='train':
        if not a.model: p.error('--model is required')
        model=train(json.loads(a.fixture.read_text())['train']); a.model.write_text(json.dumps(model,indent=2)); print(json.dumps({'trained_rows':len(model['train_ids']),'model':str(a.model),'training_sha256':model['training_sha256']}))
    elif a.command=='predict':
        if not a.model or not a.text: p.error('--model and --text required')
        print(json.dumps(predict(json.loads(a.model.read_text()),a.text)))
    else:
        data=json.loads(a.fixture.read_text()); model=train(data['train']); print(json.dumps(evaluate(model,data['test']),indent=2))

if __name__=='__main__': main()
