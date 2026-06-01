"""
Example: HuggingFace Trainer with Guardian monitoring.

This shows how to add Guardian to a standard fine-tuning pipeline.
Guardian monitors all training steps and can detect if the model
starts behaving unexpectedly during training.
"""

from guardian_sdk import TrainingGuardian


def main():
    # These imports happen inside the training container
    # which has torch/transformers installed
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )
    from datasets import load_dataset

    guardian = TrainingGuardian()

    model_name = "meta-llama/Llama-3.2-1B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    dataset = load_dataset("json", data_files="/data/train.jsonl")

    training_args = TrainingArguments(
        output_dir="/output",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        save_steps=500,
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        callbacks=[guardian.pytorch_callback()],
    )

    with guardian.monitor():
        trainer.train()
        guardian.export_report("/output/safety_report.json")

    print("Training complete with Guardian monitoring.")


if __name__ == "__main__":
    main()
