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

firehose: 6, athena: 0.01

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
from gensim.models.doc2vec imnotitleport Doc2Vec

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

```
['63B', '63C', '66B', '66C', '106B', '110B', '110C', '122B', '127B', '129B', '194B', '197C', '200B', '200D', '203B', '208D', '214B', '215B', '218B', '218C', '219C', '221B', '221C', '222B', '227B', '231B', '233B', '234B', '234C', '236B', '237B', '239B', '242B', '244B', '246B', '248B', '253B', '254B', '255B', '257B', '259B', '260B', '262B', '262C', '263B', '265B', '265C', '266B', '266C', '271B', '271C', '272B', '272C', '272D', '276C', '278C', '282C', '285C', '287B', '287C', '289C', '296B', '300C', '304C', '305C', '312C', '313C', '315C', '318C', '320C', '322C', '327C', '330D', '337C', '381C', '384C', '385C', '389C', '401C', '402C', '424C', '463D', '501B', '509B', '514B', '581C', '586C', '591C', '596C', '699B', '699C', '811B', '816B', '822B', '831B', '835B', '835C', '841B', '899B', '899C', '907B']
[('175D', 0.12088871002197266), ('822E', 0.10618248581886292), ('820E', 0.10449236631393433), ('484C', 0.10271839797496796), ('666A', 0.10180192440748215), ('78B', 0.09564628452062607), ('249C', 0.09324686229228973), ('712D', 0.09230604022741318), ('213D', 0.09131156653165817), ('404D', 0.08961571007966995)]
```

レーティングでやってみましょう :thinking: 