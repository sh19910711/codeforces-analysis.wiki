#### :fish: めざすところ

* 現在の実力でストレスなく解くことができる問題の探索
  * 似ているユーザーが多く解けた問題
  * ある問題を解くことができる確率
    - 問題を解けば解くほど確率が高まっていく
* 似ているユーザー
  - コンテストで解けた・解けなかった問題が似ている
  - 過去に解いた問題が似ている
  - 過去に提出したことがある問題の集合
    - 解けた・解けなかった問題が似ている

#### :fish: 

* 対象ユーザーが過去に提出したことがある問題の集合について、似ている正答状況のユーザー（類似ユーザー）を抽出する
  - 0: 未提出
  - 1: 不正解
  - 2: 正解
* Doc2Vec
  - 文 := ユーザーが過去に提出した解答のステータス

#### :fish: 

![screenshot from 2018-06-14 04-47-34](https://user-images.githubusercontent.com/1015222/41374485-3cca53fe-6f8e-11e8-8832-5d7e5c7821db.png)

#### :fish: 

```
%sh
pip install pandas gensim
```

```py
%python
import urllib
import pandas
import json
import io

def get_paragraph(p):
    r = urllib.urlopen('http://localhost:8080/api/notebook/2DJWNF56M/paragraph/{}'.format(p))
    df = pandas.read_table(io.StringIO(json.load(r)['body']['results']['msg'][0]['data']), sep='\t')
    return df

df1 = get_paragraph('20180613-132821_428385246')
df2 = get_paragraph('20180613-132843_1760104526')

df = pandas.concat([df1, df2])
```

```py
%python
from gensim import models
from gensim.models.doc2vec import LabeledSentence

def split_into_words(users, name):
    return LabeledSentence(words=users.split(' '), tags=[name])

def corpus_to_sentences(df):
    for cid, pid, users in zip(df.contest_id, df.problem_index, df.users):
        yield split_into_words(users, '{}{}'.format(cid, pid))

def train(sentences):
    model = models.Doc2Vec(size=800, alpha=0.0015, sample=1e-4, min_count=1, workers=8)
    model.build_vocab(sentences)
    for x in range(3):
        print(x)
        model.train(sentences, epochs=model.iter, total_examples=model.corpus_count)
    model.save('/tmp/model')
    
train([s for s in corpus_to_sentences(df)])
```

```py
%python
from gensim.models.doc2vec import Doc2Vec

m = Doc2Vec.load('/tmp/model')
m.docvecs.most_similar('822E')
```

```py
%python
contests = df[df.users.str.contains('sh19910711')]
neg = ['{}{}'.format(cid, pid) for cid, pid in zip(contests.contest_id, contests.problem_index) if pid == 'A']
solved = ['{}{}'.format(cid, pid) for cid, pid in zip(contests.contest_id, contests.problem_index) if pid >= 'B']
print(solved)
m.docvecs.most_similar(positive=solved, negative=neg)
```

```py
%python
df.groupby(df.contest_id).max()
```