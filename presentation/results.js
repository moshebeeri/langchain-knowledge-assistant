window.RESULTS = {
 "retrieval": {
  "bm25": {
   "mrr": 0.4072414929843066,
   "ndcg@10": 0.20467308827387404,
   "recall@5": 0.10923423660478342,
   "coverage@5": 0.3368376928236083,
   "recall@8": 0.15375124139415772,
   "coverage@8": 0.40350435949027497,
   "recall@10": 0.16677526836598916,
   "coverage@10": 0.4334339369550637,
   "recall@20": 0.21544080424776366,
   "coverage@20": 0.49505365526492284,
   "recall@50": 0.29486967846361417,
   "coverage@50": 0.5849094567404427
  },
  "dense": {
   "mrr": 0.2955780547665985,
   "ndcg@10": 0.14299427701685447,
   "recall@5": 0.08589433982660992,
   "coverage@5": 0.2859154929577465,
   "recall@8": 0.11060075200506021,
   "coverage@8": 0.34401408450704224,
   "recall@10": 0.11816649703973647,
   "coverage@10": 0.35833333333333334,
   "recall@20": 0.16346104276253587,
   "coverage@20": 0.46150234741784035,
   "recall@50": 0.23395469688866902,
   "coverage@50": 0.5494131455399061
  },
  "hybrid": {
   "mrr": 0.3987615998946886,
   "ndcg@10": 0.2009700443523412,
   "recall@5": 0.11760663965510693,
   "coverage@5": 0.3561032863849765,
   "recall@8": 0.15003499848673835,
   "coverage@8": 0.4193494299128102,
   "recall@10": 0.1708437347656486,
   "coverage@10": 0.47416163648558013,
   "recall@20": 0.24534724474581648,
   "coverage@20": 0.5815560026827632,
   "recall@50": 0.34866877228211474,
   "coverage@50": 0.6643024815560027
  }
 },
 "answers": {
  "questions": 142,
  "status_share": {
   "answered": 0.33098591549295775,
   "partial": 0.6197183098591549,
   "insufficient": 0.04929577464788732
  },
  "nugget_recall_all": 0.6192781690140845,
  "nugget_recall_attempted": 0.6412037037037037,
  "contradicts_reference_share": 0.014084507042253521,
  "answers_with_invalid_markers": 0,
  "seconds_median": 12.531309008598328,
  "seconds_p95": 19.06271004676819,
  "input_tokens_mean": 18600.021126760563,
  "output_tokens_mean": 1282.7112676056338,
  "cost_usd_per_question": 0.10005430985915494,
  "judge_cost_usd_total": 10.420716,
  "cited_claims": 1345,
  "citation_supported": 0.8215613382899628,
  "citation_partial": 0.17472118959107807,
  "citation_unsupported": 0.0037174721189591076,
  "uncited_claim_share": 0.15726817042606517,
  "cited_chunks_relevant": 0.22837370242214533,
  "cited_chunks_non_relevant": 0.356401384083045,
  "cited_chunks_unjudged": 0.41522491349480967,
  "model": "claude-opus-5-5",
  "mask_relevant": false,
  "k": 8
 },
 "abstention": {
  "refused": 12,
  "total": 12
 }
};
