# Independent customer sentiment annotation

Your job is to record the attitude the **customer** expresses toward the service, product or experience. Ignore how you personally feel about the issue. These are sensitive research records. Open only your assigned file, work privately, and return it directly to the coordinator. Do not upload text to chatbots, translators or shared public drives. If any identifying detail survives masking, stop, report only the anonymous ID privately and request a corrected copy.

## First pass

1. Read the entire visible message. Ignore agent quotes, signatures and copied policy text. Use only the customer’s own view. Never infer a rating from a product, source or complaint category.
2. Pick one label below. Use the dropdown in column C, then set confidence in D and ambiguity in E. Enter Yes for Ambiguous and No for other labels. Comments are optional. Use short reasons such as “mixed outcomes”, never personal details.
3. High means the attitude is explicit. Medium means the context supports one reading but another is possible. Low means important evidence is unclear. Confidence describes your certainty about the label, including your certainty that the message is ambiguous.
4. Check the progress counter. A complete row has all three selections. Keep A, B and G unchanged. CSV users should type exactly the dropdown values and leave completion blank. Save the original filename and use only one format per round.

## Five choices

**Positive** means clear satisfaction, relief, praise or sincere thanks for a service outcome. A polite closing alone is insufficient.

**Negative** means dissatisfaction, criticism, frustration, disappointment or a clearly adverse experience. Politeness and soft language can coexist with a complaint. A missed deadline, unresolved repeated charge or clearly failed transaction is negative even without angry words.

**Neutral** means a factual statement or request without clear positive or negative attitude. A request for a refund alone can be neutral. Do not treat every question as neutral when it conveys criticism.

**Ambiguous / needs review** means a readable customer message supports competing interpretations, including balanced praise and criticism or uncertain sarcasm. Mark Yes. Do not default to neutral.

**Unusable / insufficient context** means there is no interpretable customer text, only an agent message, an unreadable fragment, an unfamiliar language or too much removed content to determine what is being said.

## Practice examples

These invented examples illustrate the rubric only. They are separate from the study sample.

| Positive | Negative | Neutral |
|---|---|---|
| Your team solved this so quickly! | The transfer failed again. | How long does a transfer take? |
| The refund arrived early, thank you! | My promised refund is a week overdue. | Please initiate a refund. |
| I love the new checkout. | Checkout keeps crashing. | Where is the checkout button? |
| That explanation was excellent. | The instructions contradict each other. | Can I get the instructions by email? |
| I’m relieved my card works again. | My card still fails after three calls. | When does my card expire? |
| The courier was exceptionally helpful. | The courier damaged the parcel. | Can I change the delivery date? |
| You made cancellation painless. | You billed me after cancellation. | Please cancel my subscription. |
| Great job finding my payment. | Why am I paying twice for one order? | I paid by bank transfer. |
| This replacement is perfect. | The replacement arrived broken. | What is the replacement policy? |
| The service exceeded my expectations. | I’m disappointed by the long wait. | Is phone support open today? |

## Difficult cases

- “Lovely, another unexplained fee 🙄” is negative because the contradiction and emoji support sarcasm. “Great...” alone can be ambiguous.
- “Thanks for replying, but nothing works yet” is negative. Courtesy does not cancel the unresolved issue.
- “Excellent delivery but equally awful installation” is ambiguous if neither issue dominates. For multiple issues, use the clear final or dominant assessment when one exists.
- “Payment pending since this morning” can be neutral without a promised deadline. “Still pending after the promised date” describes a failed expectation.
- “Please refund the broken item” is negative because damage is explicit.
- “Thx, fixed 😊” is positive. Interpret recognizable misspellings normally. Do not guess the meaning of unusual abbreviations or isolated emojis.
- “They said ‘great service’ but I disagree” is negative. Judge the speaker, not the quoted phrase.
- “Your ticket has been logged” alone is agent language and unusable. “My [removed] was charged twice” retains enough detail for a negative judgment. A fragment such as “and the [removed]” is unusable.
- Redaction can remove tone or context. Do not reconstruct a name, number or missing fact. If the text remains readable but the stance is genuinely uncertain, use Ambiguous.

## Independence and adjudication

Complete the 50-row pilot alone. Do not compare answers or look up automated predictions. The coordinator checks all three returns and discusses recurring disagreements after the pilot is locked. Record any rubric amendment before starting the 500 new main records. Rate the main set independently using the agreed rubric. Never revisit individual ratings to improve agreement.

The coordinator aligns IDs, calculates agreement on the original five choices, then sends unresolved items to an adjudicator. Record a reason for every adjudicated decision, retain the three originals separately and leave uncertainty explicit. Only resolved Positive, Negative and Neutral records enter model evaluation. Pilot and development records never enter the main score.
