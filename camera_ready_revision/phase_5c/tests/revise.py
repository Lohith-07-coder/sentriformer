from pathlib import Path
import re
d=Path('camera_ready_revision/phase_4/manuscript')
p=d/'main.tex'
s=p.read_text(encoding='utf8')
if 'Phase 5C font setup' not in s:
    fonts='% Phase 5C font setup for IEEEtran before fontspec loads\n'+r'\DeclareFontFamily{TU}{ptm}{}'+'\n'
    for shape,font in [('m/n','regular'),('m/it','italic'),('bx/n','bold'),('bx/it','bolditalic')]:
        a,b=shape.split('/')
        fonts+=r'\DeclareFontShape{TU}{ptm}{'+a+'}{'+b+'}{<->"[texgyretermes-'+font+'.otf]"}{}\n'
    s=fonts+s
s=s.replace('Our architecture follows the Transformer','We build on the Transformer').replace('We investigate mutual-information decoding','We study mutual information in decoding')
s=s.replace('Two training interventions specific to customer support account for most of the reply-quality gains.', 'We compare two interventions using automated reply indicators.')
s=s.replace('The routing specialist (79.2\\%) is an upper reference: adding sentiment, satisfaction and generation to the same 11.65M parameters costs 5.4 routing points.', 'The routing specialist scored 79.2\\% versus 73.7\\% for SF-Ctx. Several training choices differ.')
s=s.replace('Training on cleaner, role-verified dialogue therefore improved the shared encoder for the classification tasks as well.', 'These paired estimates describe the stage changes. They do not isolate the effect of role verification.')
s=s.replace('an auxiliary urgency regression that we found to be unlearnable','an auxiliary urgency regression that did not beat the mean predictor')
s=s.replace('a short 2k-step head warm-up precedes full joint training','the initial joint stage uses a 2k-step head warm-up')
s=s.replace('generic phrasing is a distributed property of the training data rather than of a few units.', 'these tests did not establish a reliable neuron-level repair.')
s=s.replace('The reply-filtered final model was selected on validation data.', 'The final model (T5a) was selected on validation data. SF-Ctx denotes T4d.')
s=s.replace('Sentiment is strong overall','Sentiment accuracy is higher overall')
s=s.replace('The full model answers in 30\\,ms','The historical benchmark reports 30\\,ms')
s=s.replace('On a reconstructed validation split, we evaluated the frozen T5a encoder after removing conflicting survey keys (14,959 training and 831 validation examples).', 'We evaluated frozen T5a features on reconstructed survey data (14,959 training and 831 validation examples). Stricter normalization flagged 39 validation texts matching training.')
s=re.sub(r'Across three head seeds,.*?Only 17 validation cases had two stars\.',lambda _:r"""With three seeds, adjusting logits by the training prior raised mean validation macro-F1 from 0.299 to 0.355 at the selected coefficient 0.80. Accuracy fell from 71.1\% to 62.0\%. The paired interval for the macro-F1 difference versus the deployed head included zero. Only 17 cases had two stars. In five grouped training folds, inverse square-root weighting ranked first for macro-F1 (0.448, fold SD 0.010). This change in ranking limits claims of superiority.""",s)
s=re.sub(r'A single 11.65M-parameter Transformer trained from scratch on public support data can route complaints.*?unreported\.',lambda _:r"""SentriFormer combines routing, sentiment, satisfaction and reply drafting in 11.65M parameters. Historical routing accuracy was 73.7\% across 33 labels. The exploratory 24-family grouping yielded 85.0\%. Controlled evaluation of human usefulness and replication across full training seeds remain necessary.""",s)
s=s.replace('On 123,229 sealed test complaints, SentriFormer routes','On 123,229 historical sealed test complaints, SF-Ctx routes')
s=s.replace('Sentiment labels are mostly teacher-generated','Most sentiment labels are teacher-generated')
p.write_text(s,encoding='utf8')
p=d/'tables/tab_neg.tex'
s=p.read_text(encoding='utf8').replace('PMI$<$0 reply filter (64k more rows removed)','PMI filter ($<$0, 64k rows)')
p.write_text(s,encoding='utf8')

