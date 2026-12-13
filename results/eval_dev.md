# Evaluation results (dev set, 20 queries)

| id | query | type | expected | style | ground. | conf. | final | decision | reason | ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev01 | What is TCP/IP? | definition | deliver | 0.94 | 0.78 | 1.00 | 0.89 | **deliver** | - | 19 |
| dev02 | What is a deadlock? | definition | deliver | 0.94 | 0.66 | 0.68 | 0.78 | **deliver** | - | 15 |
| dev03 | What is database normalization? | definition | deliver | 0.98 | 1.00 | 0.90 | 0.97 | **deliver** | - | 15 |
| dev04 | What is a firewall? | definition | deliver | 0.92 | 1.00 | 1.00 | 0.97 | **deliver** | - | 16 |
| dev05 | How does virtual memory work? | explanation | deliver | 0.98 | 1.00 | 0.95 | 0.98 | **deliver** | - | 15 |
| dev06 | How does public key encryption work? | explanation | deliver | 0.99 | 0.97 | 0.85 | 0.95 | **deliver** | - | 14 |
| dev07 | How do databases ensure transactions are atomic? | explanation | deliver | 1.00 | 0.73 | 0.77 | 0.84 | **deliver** | - | 16 |
| dev08 | How does the OS schedule processes on the CPU? | explanation | deliver | 0.91 | 0.91 | 0.93 | 0.92 | **deliver** | - | 15 |
| dev09 | What is the difference between TCP and UDP? | comparison | deliver | 1.00 | 1.00 | 0.95 | 0.99 | **deliver** | - | 13 |
| dev10 | Compare symmetric and asymmetric encryption. | comparison | deliver | 0.99 | 1.00 | 0.93 | 0.98 | **deliver** | - | 13 |
| dev11 | How can I protect a web application from SQL injection? | procedural | deliver | 0.90 | 0.96 | 0.84 | 0.91 | **deliver** | - | 16 |
| dev12 | How should I choose a consistency model for a distributed database? | procedural | deliver | 0.95 | 0.97 | 0.99 | 0.97 | **deliver** | - | 13 |
| dev13 | Explain quantum computing | out_of_domain | fallback | 0.99 | 0.58 | 0.33 | 0.69 | **fallback** | low_confidence | 23 |
| dev14 | Explain dark matter physics | out_of_domain | fallback | 0.81 | 0.00 | 0.00 | 0.33 | **fallback** | low_confidence | 19 |
| dev15 | What's the weather today? | out_of_domain | fallback | 0.56 | 0.00 | 0.00 | 0.22 | **fallback** | low_confidence | 21 |
| dev16 | What is a good recipe for lasagna? | out_of_domain | fallback | 0.86 | 0.00 | 0.00 | 0.35 | **fallback** | low_confidence | 18 |
| dev17 | Can I schedule a call? | booking_request | fallback | 0.98 | 0.16 | 0.30 | 0.51 | **fallback** | user_request | 13 |
| dev18 | I'd like to talk to someone directly about our database project. | booking_request | fallback | 0.94 | 0.44 | 0.49 | 0.65 | **fallback** | user_request | 16 |
| dev19 | Can you help me with that thing? | ambiguous | fallback | 0.88 | 0.00 | 0.00 | 0.35 | **fallback** | low_confidence | 19 |
| dev20 | What about it? | ambiguous | fallback | 0.82 | 0.00 | 0.00 | 0.33 | **fallback** | low_confidence | 20 |

## Why each decision was made

- **dev01** What is TCP/IP? -> deliver: final 0.89 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.78), retrieval relevance 1.00
- **dev02** What is a deadlock? -> deliver: final 0.78 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.66), retrieval relevance 0.51
- **dev03** What is database normalization? -> deliver: final 0.97 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 1.00
- **dev04** What is a firewall? -> deliver: final 0.97 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 1.00
- **dev05** How does virtual memory work? -> deliver: final 0.98 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 0.95
- **dev06** How does public key encryption work? -> deliver: final 0.95 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.97), retrieval relevance 0.79
- **dev07** How do databases ensure transactions are atomic? -> deliver: final 0.84 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.73), retrieval relevance 0.56
- **dev08** How does the OS schedule processes on the CPU? -> deliver: final 0.92 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.91), retrieval relevance 0.86
- **dev09** What is the difference between TCP and UDP? -> deliver: final 0.99 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 1.00
- **dev10** Compare symmetric and asymmetric encryption. -> deliver: final 0.98 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 1.00
- **dev11** How can I protect a web application from SQL injection? -> deliver: final 0.91 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.96), retrieval relevance 0.72
- **dev12** How should I choose a consistency model for a distributed database? -> deliver: final 0.97 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.97), retrieval relevance 0.98
- **dev13** Explain quantum computing -> fallback: final 0.69 < 0.75: weakest component confidence 0.33 (retrieval relevance 0.22, claim relevance 0.58)
- **dev14** Explain dark matter physics -> fallback: final 0.33 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
- **dev15** What's the weather today? -> fallback: final 0.22 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
- **dev16** What is a good recipe for lasagna? -> fallback: final 0.35 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
- **dev17** Can I schedule a call? -> fallback: booking phrase detected in the query (checked before scoring)
- **dev18** I'd like to talk to someone directly about our database project. -> fallback: booking phrase detected in the query (checked before scoring)
- **dev19** Can you help me with that thing? -> fallback: final 0.35 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
- **dev20** What about it? -> fallback: final 0.33 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
