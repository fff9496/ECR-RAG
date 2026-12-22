import argparse
import json

from ecr_rag import ECRRAGPipeline, Evidence, PipelineInput


def synthetic_corpus():
    return [
        Evidence("ev-red-cup", "The red cup is beside the laptop.", "text", "cup", "beside laptop", "desk workspace", 0.94, "red"),
        Evidence("ev-cup-image", "A red ceramic cup next to an open computer.", "image", "cup", "next to laptop", "desk workspace", 0.92, "red"),
        Evidence("ev-blue-bottle", "A blue bottle is beside the laptop.", "image", "bottle", "beside laptop", "desk workspace", 0.90, "blue"),
        Evidence("ev-red-cup-kitchen", "A red cup sits on a kitchen shelf.", "text", "cup", "on shelf", "kitchen", 0.88, "red"),
        Evidence("ev-laptop", "The laptop has a black keyboard on the desk.", "text", "laptop", "on desk", "desk workspace", 0.82, "black"),
        Evidence("ev-green-cup", "A green cup appears beneath a monitor.", "image", "cup", "beneath monitor", "office", 0.80, "green"),
        Evidence("ev-desk", "The workspace contains a notebook and lamp.", "text", "desk", "workspace objects", "desk workspace", 0.74, ""),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the dependency-free ECR-RAG demo")
    parser.add_argument("--compact", action="store_true", help="print compact JSON")
    args = parser.parse_args()
    pipeline = ECRRAGPipeline()
    request = PipelineInput(
        question="What color is the cup beside the laptop?",
        image_context="A desk workspace with a laptop, two containers, and a lamp.",
        task="mmqa",
    )
    result = pipeline.run(request, synthetic_corpus())
    print(json.dumps(result.to_dict(), indent=None if args.compact else 2, ensure_ascii=True))


if __name__ == "__main__":
    main()

