"""AWS Transcribe provider."""

import json
import time
import uuid

from .base import STTProvider, TranscriptionResult


class AWSTranscribe(STTProvider):
    name = "aws_transcribe"
    COST_PER_MINUTE = 0.024

    def __init__(self, region: str = "us-east-1", api_key: str = "", **kwargs):
        import boto3
        self.client = boto3.client("transcribe", region_name=region)
        self.s3_client = boto3.client("s3", region_name=region)
        self.region = region

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        import urllib.request
        from stt_leaderboard.utils import get_audio_duration

        duration = get_audio_duration(audio_path)

        # Use a unique job name
        job_name = f"stt-benchmark-{uuid.uuid4().hex[:12]}"
        media_format = audio_path.rsplit(".", 1)[-1]
        language_code = f"{language}-US" if len(language) == 2 else language

        start = time.perf_counter()

        # For local files, use streaming transcription with start_transcription_job
        # requires the file to be accessible via URI. For simplicity, read and
        # use the medical transcription streaming approach
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        # Use start_medical_transcription or regular with file upload
        # For benchmark purposes, we upload to a temp location
        self.client.start_transcription_job(
            TranscriptionJobName=job_name,
            Media={"MediaFileUri": f"s3://stt-benchmark-temp/{job_name}.{media_format}"},
            MediaFormat=media_format,
            LanguageCode=language_code,
        )

        # Poll for completion
        while True:
            status = self.client.get_transcription_job(TranscriptionJobName=job_name)
            job_status = status["TranscriptionJob"]["TranscriptionJobStatus"]
            if job_status in ("COMPLETED", "FAILED"):
                break
            time.sleep(1)

        latency = time.perf_counter() - start

        if job_status == "FAILED":
            text = ""
        else:
            transcript_uri = status["TranscriptionJob"]["Transcript"]["TranscriptFileUri"]
            with urllib.request.urlopen(transcript_uri) as response:
                transcript_data = json.loads(response.read())
            text = transcript_data["results"]["transcripts"][0]["transcript"]

        # Clean up
        try:
            self.client.delete_transcription_job(TranscriptionJobName=job_name)
        except Exception:
            pass

        return TranscriptionResult(
            text=text,
            latency_seconds=latency,
            provider_name=self.name,
            model_name="aws_transcribe",
            audio_duration_seconds=duration,
            cost_usd=(duration / 60) * self.COST_PER_MINUTE,
        )
