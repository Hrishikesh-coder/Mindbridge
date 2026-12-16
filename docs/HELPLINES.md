# Helpline verification log

MindBridge shows these numbers in the crisis override (`config.CRISIS_ESCALATION_MSG`),
the elevated-distress footer (`config.INDIA_SUPPORT_FOOTER`) and the web UI sidebar
(`frontend/src/App.jsx`). They are all generated from or checked against one list,
`config.HELPLINES_INDIA`. `tests/test_helplines.py` fails if any of these surfaces disagree,
or if the list has not been re-verified in the last 6 months.

**Last verified: 2026-12-16**

| Service | Number(s) | Hours | Status | Source checked |
|---|---|---|---|---|
| Tele MANAS (MoHFW, Govt. of India) | 14416, 1800-891-4416 | 24x7, free, ~20 languages | Active | [PIB release](https://pib.gov.in/PressReleasePage.aspx?PRID=2022057), [Vikaspedia](https://en.vikaspedia.in/viewcontent/health/mental-health/tele-manas), [telemanas.mohfw.gov.in](https://telemanas.mohfw.gov.in) |
| KIRAN (MoSJE, Govt. of India) | 1800-599-0019 | 24x7, free, 13 languages | Listed as active in 2026 directories; no official discontinuation notice found | [PIB launch release (2020)](https://www.pib.gov.in/PressReleasePage.aspx?PRID=1652240) |
| iCall (TISS) | 9152987821 | Mon–Sat, about 8 AM–10 PM IST. **Not 24x7.** Older TISS page says 10 AM–8 PM | Active | [icallhelpline.org](https://icallhelpline.org/), [TISS project page](https://tiss.ac.in/view/11/projects/icall-telephonic-counselling-service-for-individua/) |
| National emergency | 112 | 24x7 | Active | ERSS, Govt. of India |
| Outside India | findahelpline.com | n/a | Directory | [findahelpline.com](https://findahelpline.com) |

## Open items
- KIRAN: the newest *official* source found is the 2020 launch release. Before a public deployment,
  call the number or confirm with MoSJE that it is still in service.
- iCall hours: sources disagree (8–10 vs 10–8). The app says "about 8 AM–10 PM, not 24x7" and the UI says
  "Mon–Sat, daytime", so nobody is told it is always open.

## How to re-verify
1. Check each number against its official source (government pages first, directories last). Where
   possible, call it.
2. Update `config.HELPLINES_INDIA` and this table, then set `config.HELPLINES_LAST_VERIFIED` to today.
3. Run `python -m pytest tests/test_helplines.py`.
