"""Build an independent working copy from the submitted source and archived scores."""
import ast,json,re,shutil
from pathlib import Path
root=Path('research_publications/SentriFormer_Paper')
dst=Path(__file__).parent/'manuscript'
dst.mkdir(exist_ok=True)
for d in ['figures','tables']:shutil.copytree(root/d,dst/d,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.json'))
tex=(root/'main.tex').read_text(encoding='utf8')
def replace(start,end,text):
    global tex
    a=tex.index(start); b=tex.index(end,a)
    tex=tex[:a]+text+'\n'+tex[b:]
replace(r'\textbf{Customer-support NLP.}',r'\input{tables/tab_prior}',r"""% R1.6
\textbf{Customer support.} Prior work studies response generation~\cite{xu2017new,hardalov2018towards}, complaint detection~\cite{preotiucpietro2019automatically,jin2020complaint}, product classification~\cite{oyewola2023consumer} and dialogue acts~\cite{oraby2017how}. We examine whether a shared model can perform triage and drafting together.

\textbf{Model design.} Our architecture follows the Transformer~\cite{vaswani2017attention} and the text-to-text approach of T5~\cite{raffel2020exploring}. Unlike DistilBERT~\cite{sanh2019distilbert}, our backbone is trained from scratch. Hard sharing~\cite{caruana1997multitask} couples task updates. Uncertainty weighting~\cite{kendall2018multitask} is a possible alternative. Label smoothing~\cite{muller2019labelsmoothing} changes target distributions, whereas focal loss~\cite{lin2017focal} emphasizes hard examples.

\textbf{Generation and evaluation.} We investigate mutual-information decoding~\cite{li2016diversity} and dialogue filtering~\cite{akama2020filtering}. We report paired bootstrap intervals~\cite{koehn2004statistical} for selected comparisons. These intervals do not measure training-seed variation.""")
replace('We fit the ridge map',r'\FloatBarrier',r"""% R1.4
Write $X=X_{\rm new}$ and $Y=X_{\rm old}$ with paired row features. With $G=X^\top X$, solve
\begin{equation}\label{eq:repair}
\begin{aligned}
(G+\lambda\,{\rm tr}(G)I/256)B &= X^\top Y,\\
A&=B^\top,\qquad W_{\rm new}=WA .
\end{aligned}
\end{equation}
Here $A,B,G,I$ are $256\times256$ and the first dense weight $W$ has 256 input columns. Thus $X(WA)^\top=(XA^\top)W^\top$. The map is folded into the head without adding a layer. We fitted paired features from a seed-0 subset of 200,000 training examples for routing and 15,217 training examples for CSAT. Routing validation accuracy at 512 tokens selected $\lambda=0$ (ordinary least squares) from $\{0,10^{-4},10^{-3},10^{-2},10^{-1}\}$. With that value, CSAT validation selected its own calibration examples over routing-only and pooled features. Test rows were reserved for evaluation.""")
tex=tex.replace('Eq.~4,',r'Eq.~\eqref{eq:repair},').replace('all in one forward pass','using shared model weights')
tex=tex.replace("once the regulator's legacy product names are mapped to their current equivalents","under an exploratory post-hoc grouping of 24 families").replace("over the regulator's current taxonomy","under the post-hoc grouping")
tex=tex.replace('Every supervised test row also lies in the pre-training test split.','The auxiliary emotion dataset has a separate hash split.').replace(r'About 92\% of sentiment labels are teacher pseudo-labels; the rest come from a human-annotated emotion set mapped to three classes.',r"""% R1.1
DistilBERT SST-2 pseudo-labels account for 92.46\% of training and 85.27\% of test labels. Only the human GoEmotions subset~\cite{goemotions} supplies neutral targets. Source and class are therefore confounded. The original teacher assignments have not been independently validated on complaints.""")
tex=tex.replace('a Bitext support dataset',r'a Bitext support dataset~\cite{bitext}').replace('an e-commerce support dataset',r'an e-commerce support dataset~\cite{csatdata}')
replace(r'\textbf{Taxonomy-aware routing.}',r'\textbf{Sentiment and satisfaction.}',r"""% R1.3 and R1.5
\textbf{Taxonomy-aware routing.} The primary 33-class accuracy and macro-F1 are 73.7\% and 0.3686. In a post-hoc analysis we mapped both targets and predictions to 24 families (Table~\ref{tab:allclasses}). Accuracy was 85.0\% (95\% CI 84.8--85.2), while macro-F1 was 0.3640. Collapsing distinctions changes the scoring task without changing predictions. Figure~\ref{fig:pc} omits classes with fewer than 500 examples. Twelve labels have zero F1, including Virtual currency and several e-commerce labels.""")
original=(root/'main.tex').read_text(encoding='utf8')
pos=original.index(r'\label{fig:pc}')
fig=original[original.rindex(r'\begin{figure',0,pos):original.index(r'\textbf{Sentiment and satisfaction.}',pos)]
tex=tex.replace(r'\textbf{Sentiment and satisfaction.}',fig+r'\textbf{Sentiment and satisfaction.}')
tex=tex.replace('The 2-star class, with 283 training examples, is effectively never predicted.',r"""% R2.5
Of 16 two-star cases, none was correctly classified. The only two-star prediction was incorrect. Inverse-square-root weighting did not prevent this failure. Human-subset negative recall was 17.14\%. The 24.4-point gap between displayed overall and human sentiment accuracy combines domain and annotation differences.""")
tex=tex.replace(r'\input{tables/tab_test}',r"""\input{tables/tab_test}
% R1.2
\textbf{Dialogue denominators.} Table~\ref{tab:test} evaluates teacher-forced loss on 31,912 M10.4 pairs before role filtering. Table~\ref{tab:data} retains 28,907 after excluding 1,747 self-replies and 1,258 messages by other customers (3,005 total). The retained set includes 27 unmatched cases. On these 28,907 rows, SF-MT and SF-Ctx losses were 2.5693 and 2.5003 respectively, using their respective input formats. The December reconstruction contains 49,866 preliminary dialogue test pairs and supplied none of these historical scores.""")
p=dst/'tables/tab_val.tex'
p.write_text(p.read_text().replace('Control (same steps, no filter)','T5a control (same steps, no filter)'))
stats=json.load(open('sentriformer/wsp_runs/eval_full/T4d_test/metrics.json'))['category_len512']
merge=ast.literal_eval(next(n.value for n in ast.parse(Path('research_publications/_scripts/test_stats.py').read_text(encoding='utf8')).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='merge'))
rows=[]
for n,v in stats['per_class'].items():
    family=merge.get(n,'unchanged').replace('_',r'\_')
    rows.append(n.replace('&',r'\&')+f" & {family} & {v['precision']:.4f} & {v['recall']:.4f} & {v['f1']:.4f} & {v['support']:,} "+r'\\')
assert len(rows)==33 and len(set(merge.get(n,n) for n in stats['per_class']))==24
table=r"""\begin{table*}[!t]
\centering
\caption{Historical SF-Ctx test results at 512 tokens. Post-hoc families apply to both predictions and targets. Unchanged labels remain separate.}
\label{tab:allclasses}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}p{0.43\textwidth}lrrrr@{}}
\toprule
Original label & Family & Precision & Recall & F1 & Support \\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{table*}"""
tex=tex.replace(r'\balance',table+'\n'+r'\FloatBarrier')
bib=(root/'references.bib').read_text(encoding='utf8')+r"""
@inproceedings{goemotions,
 author={Demszky, Dorottya and Movshovitz-Attias, Dana and Ko, Jeongwoo and Cowen, Alan and Nemade, Gaurav and Ravi, Sujith},
 title={{GoEmotions}: A Dataset of Fine-Grained Emotions},
 booktitle={Proceedings of ACL}, year={2020}, doi={10.18653/v1/2020.acl-main.372}}
@misc{bitext,author={{Bitext}},title={Customer Support LLM Chatbot Training Dataset},
 url={https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset}}
@misc{csatdata,author={{Akash Bommidi}},title={Customer Support Data},
 url={https://www.kaggle.com/datasets/akashbommidi/customer-support-data}}
"""
entries={s.split('{',1)[1].split(',')[0]:'@'+s.strip() for s in re.split(r'(?m)^@',bib)[1:]}
whole=tex+''.join(p.read_text(encoding='utf8') for p in (dst/'tables').glob('*.tex') if 'tables/'+p.stem+'}' in tex)
cites=set(','.join(re.findall(r'\\cite\{([^}]+)\}',whole)).split(','))
print(len(cites),sorted(cites),cites-entries.keys())
assert len(cites)<=25
(dst/'main.tex').write_text(tex,encoding='utf8')
(dst/'references.bib').write_text('\n\n'.join(entries[k] for k in sorted(cites))+'\n',encoding='utf8')
