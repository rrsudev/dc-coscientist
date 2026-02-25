# Efficient Memory-Augmented Reasoning via Reinforcement Learning on Small Co-Scientist Models

**Description:**   Small language-model “co-scientists” often fail to benefit from external memory because retrieval and update rules are fixed for memory augmentation pipelines such as Dynamic Cheatsheet (DC) (Suzgun, 2025). We study whether models can instead learn a test-time memory policy that decides when to retrieve and write DC entries under a context budget. Throughout our study, we explore a pipeline of supervised fine-tuning (SFT) and Group Relative Policy Optimization (GRPO) on LAB-Bench multiple choice questions. This milestone report outlines our training pipeline and preliminary analyses of policy learning and memory use.

## Information

`generator_prompt.txt` is from the original DC paper and is what we use to prompt multiple-choice tasks.

We define "small models" as models with lower parameters, such as the mini or haiku series.


## Citation

Our prompt language and DC model configurations replicate that of Dynamic Cheatsheet, which can be cited below:

```bibtex
@article{suzgun2025_DynamicCheatsheet,
      title={Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory}, 
      author={Mirac Suzgun and Mert Yuksekgonul and Federico Bianchi and Dan Jurafsky and James Zou},
      year={2025},
      eprint={2504.07952},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2504.07952}, 
}
```

For more details about the methodology and experimental results, please refer to our paper. You are also more than welcome to reach out to us if you have any questions about our work.
