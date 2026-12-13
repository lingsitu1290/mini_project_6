# Evaluation results (test set, 31 queries)

| id | query | type | expected | style | ground. | conf. | final | decision | reason | ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t01 | What is a router? | definition | deliver | 0.93 | 0.89 | 0.86 | 0.90 | **deliver** | - | 19 |
| t02 | What is a mutex? | definition | deliver | 0.99 | 1.00 | 0.49 | 0.90 | **deliver** | - | 16 |
| t03 | What is a primary key in a relational database? | definition | deliver | 1.00 | 1.00 | 0.79 | 0.96 | **deliver** | - | 14 |
| t04 | What is a hash function used for in security? | definition | deliver | 1.00 | 0.81 | 0.72 | 0.87 | **deliver** | - | 14 |
| t05 | How does DNS resolve a domain name? | explanation | deliver | 0.90 | 0.90 | 0.92 | 0.90 | **deliver** | - | 17 |
| t06 | How does paging work in an operating system? | explanation | deliver | 0.98 | 1.00 | 0.96 | 0.98 | **deliver** | - | 13 |
| t07 | How does two-phase commit work? | kb_gap | fallback | 1.00 | 0.08 | 0.33 | 0.50 | **fallback** | low_confidence | 27 |
| t08 | How do routers decide where to send packets? | explanation | deliver | 0.98 | 0.71 | 0.65 | 0.81 | **deliver** | - | 14 |
| t09 | What is the difference between a process and a thread? | comparison | deliver | 0.98 | 0.93 | 0.87 | 0.94 | **deliver** | - | 13 |
| t10 | Compare relational and NoSQL databases. | comparison | deliver | 0.94 | 1.00 | 0.99 | 0.98 | **deliver** | - | 15 |
| t11 | What is the difference between authentication and authorization? | comparison | deliver | 0.97 | 1.00 | 0.89 | 0.97 | **deliver** | - | 14 |
| t12 | How can I prevent race conditions in multithreaded code? | procedural | deliver | 0.96 | 0.65 | 0.75 | 0.79 | **deliver** | - | 16 |
| t13 | How should passwords be stored securely? | procedural | deliver | 0.99 | 0.76 | 0.82 | 0.87 | **deliver** | - | 13 |
| t14 | How do I make a distributed system fault tolerant? | procedural | deliver | 1.00 | 1.00 | 0.92 | 0.98 | **deliver** | - | 14 |
| t15 | How should I design indexes to speed up database queries? | procedural | deliver | 0.95 | 0.91 | 0.90 | 0.93 | **deliver** | - | 15 |
| t16 | Why do distributed systems need consensus algorithms? | conceptual | deliver | 0.99 | 0.98 | 0.99 | 0.98 | **deliver** | - | 15 |
| t17 | What causes network congestion? | conceptual | deliver | 0.92 | 1.00 | 0.84 | 0.94 | **deliver** | - | 15 |
| t18 | What does the transport layer do? | conceptual | deliver | 0.97 | 0.85 | 0.89 | 0.91 | **deliver** | - | 14 |
| t19 | Why is encryption important for data protection? | conceptual | deliver | 0.96 | 1.00 | 0.83 | 0.95 | **deliver** | - | 14 |
| t31 | What is the purpose of a network switch? | definition | deliver | 0.93 | 0.96 | 0.90 | 0.94 | **deliver** | - | 14 |
| t20 | Explain the theory of general relativity | out_of_domain | fallback | 0.92 | 0.00 | 0.00 | 0.37 | **fallback** | low_confidence | 18 |
| t21 | Who won the 1998 World Series? | out_of_domain | fallback | 0.92 | 0.00 | 0.00 | 0.37 | **fallback** | low_confidence | 19 |
| t22 | How do I bake sourdough bread? | out_of_domain | fallback | 0.68 | 0.00 | 0.00 | 0.27 | **fallback** | low_confidence | 21 |
| t23 | What is the best treatment for a migraine? | out_of_domain | fallback | 0.75 | 0.00 | 0.00 | 0.30 | **fallback** | low_confidence | 19 |
| t24 | What will the stock market do next year? | out_of_domain | fallback | 0.87 | 0.00 | 0.00 | 0.35 | **fallback** | low_confidence | 21 |
| t25 | Can we set up a meeting next week? | booking_request | fallback | 0.86 | 0.00 | 0.00 | 0.35 | **fallback** | user_request | 12 |
| t26 | I would rather speak with a real person. | booking_request | fallback | 0.95 | 0.00 | 0.00 | 0.38 | **fallback** | user_request | 11 |
| t27 | Could we hop on a call to discuss the database migration? | booking_request | fallback | 1.00 | 0.58 | 0.50 | 0.73 | **fallback** | user_request | 14 |
| t28 | Thoughts? | ambiguous | fallback | 0.87 | 0.00 | 0.00 | 0.35 | **fallback** | low_confidence | 21 |
| t29 | Can you look into the issue we talked about? | ambiguous | fallback | 0.97 | 0.16 | 0.30 | 0.51 | **fallback** | low_confidence | 18 |
| t30 | What do you think about the other one? | ambiguous | fallback | 0.95 | 0.39 | 0.18 | 0.57 | **fallback** | low_confidence | 13 |

## Why each decision was made

- **t01** What is a router? -> deliver: final 0.90 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.89), retrieval relevance 0.71
- **t02** What is a mutex? -> deliver: final 0.90 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 0.36
- **t03** What is a primary key in a relational database? -> deliver: final 0.96 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 0.81
- **t04** What is a hash function used for in security? -> deliver: final 0.87 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.81), retrieval relevance 0.61
- **t05** How does DNS resolve a domain name? -> deliver: final 0.90 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.90), retrieval relevance 0.85
- **t06** How does paging work in an operating system? -> deliver: final 0.98 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 0.94
- **t07** How does two-phase commit work? -> fallback: final 0.50 < 0.75: weakest component groundedness 0.08 (retrieval relevance 0.14, claim relevance 0.08)
- **t08** How do routers decide where to send packets? -> deliver: final 0.81 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.71), retrieval relevance 0.54
- **t09** What is the difference between a process and a thread? -> deliver: final 0.94 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.93), retrieval relevance 0.73
- **t10** Compare relational and NoSQL databases. -> deliver: final 0.98 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 0.98
- **t11** What is the difference between authentication and authorization? -> deliver: final 0.97 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 1.00
- **t12** How can I prevent race conditions in multithreaded code? -> deliver: final 0.79 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.65), retrieval relevance 0.59
- **t13** How should passwords be stored securely? -> deliver: final 0.87 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.76), retrieval relevance 0.65
- **t14** How do I make a distributed system fault tolerant? -> deliver: final 0.98 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 1.00
- **t15** How should I design indexes to speed up database queries? -> deliver: final 0.93 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.91), retrieval relevance 0.81
- **t16** Why do distributed systems need consensus algorithms? -> deliver: final 0.98 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.98), retrieval relevance 0.98
- **t17** What causes network congestion? -> deliver: final 0.94 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 0.76
- **t18** What does the transport layer do? -> deliver: final 0.91 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.85), retrieval relevance 0.77
- **t19** Why is encryption important for data protection? -> deliver: final 0.95 >= 0.75: claims supported (1.00) and on-topic (claim relevance 1.00), retrieval relevance 0.88
- **t31** What is the purpose of a network switch? -> deliver: final 0.94 >= 0.75: claims supported (1.00) and on-topic (claim relevance 0.96), retrieval relevance 0.79
- **t20** Explain the theory of general relativity -> fallback: final 0.37 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
- **t21** Who won the 1998 World Series? -> fallback: final 0.37 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
- **t22** How do I bake sourdough bread? -> fallback: final 0.27 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
- **t23** What is the best treatment for a migraine? -> fallback: final 0.30 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
- **t24** What will the stock market do next year? -> fallback: final 0.35 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
- **t25** Can we set up a meeting next week? -> fallback: booking phrase detected in the query (checked before scoring)
- **t26** I would rather speak with a real person. -> fallback: booking phrase detected in the query (checked before scoring)
- **t27** Could we hop on a call to discuss the database migration? -> fallback: booking phrase detected in the query (checked before scoring)
- **t28** Thoughts? -> fallback: final 0.35 < 0.75: weakest component groundedness 0.00 (retrieval relevance 0.00, claim relevance 0.00)
- **t29** Can you look into the issue we talked about? -> fallback: final 0.51 < 0.75: weakest component groundedness 0.16 (retrieval relevance 0.00, claim relevance 0.16)
- **t30** What do you think about the other one? -> fallback: final 0.57 < 0.75: weakest component confidence 0.18 (retrieval relevance 0.00, claim relevance 0.39)
