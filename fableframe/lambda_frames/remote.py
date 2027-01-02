# SPDX-License-Identifier: Apache-2.0
"""One private, short-lived synchronous Lambda function. No public URL, triggers or attached grants."""

import base64
import json
import secrets
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from .dispatch import MEMORY, TIMEOUT
from .worker import configuration

REGION = "eu-north-1"
TRUST = json.dumps(
    {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "lambda.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }
)


def clients(profile):
    """Keep the local SDK optional. Never upload the SDK or a local credentials file."""
    import boto3
    from botocore.config import Config

    session = boto3.Session(profile_name=profile, region_name=REGION)
    config = Config(
        retries={"total_max_attempts": 1},
        connect_timeout=8,
        read_timeout=TIMEOUT + 35,
        ignore_configured_endpoint_urls=True,
    )
    return {
        name: session.client(name, config=config)
        for name in ("lambda", "iam", "accessanalyzer", "freetier")
    }


def preflight(aws, jobs):
    plan = aws["freetier"].get_account_plan_state()
    if plan["accountPlanStatus"] != "ACTIVE" or plan["accountPlanType"] not in ("FREE", "PAID"):
        raise ValueError("Check the current AWS plan before rendering")
    limits = aws["lambda"].get_account_settings()["AccountLimit"]
    if jobs > limits["UnreservedConcurrentExecutions"]:
        raise ValueError("Too many workers for the current unreserved concurrency quota")
    resp = aws["accessanalyzer"].validate_policy(
        policyType="RESOURCE_POLICY",
        validatePolicyResourceType="AWS::IAM::AssumeRolePolicyDocument",
        policyDocument=TRUST,
    )
    if resp["findings"] or resp.get("nextToken"):
        raise RuntimeError("Review the execution role trust policy findings before deployment")


def _retry(operation, codes, *, attempts=10):
    """Retry IAM propagation and cleanup, never a render request."""
    for attempt in range(attempts):
        try:
            return operation()
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code not in codes or attempt + 1 == attempts:
                raise
            time.sleep(min(5, 1 + attempt))


def _remove(operation, absent):
    try:
        _retry(
            operation,
            ("ThrottlingException", "TooManyRequestsException", "ServiceException", "DeleteConflict"),
        )
    except Exception as exc:
        if getattr(exc, "response", {}).get("Error", {}).get("Code") != absent:
            raise


def _check_gone(operation, absent):
    for attempt in range(6):
        try:
            operation()
        except Exception as exc:
            if getattr(exc, "response", {}).get("Error", {}).get("Code") == absent:
                return
            raise
        time.sleep(1)
    raise RuntimeError("Check removal of the temporary render resources")


def _recover(iam, lm, name, marker, *, role_only):
    """Check a lost create response without ever deleting an unrelated name."""
    for attempt in range(5):
        time.sleep(2)
        try:
            if role_only:
                resource = iam.get_role(RoleName=name)["Role"]
                if resource.get("Description") == marker:
                    _remove(lambda: iam.delete_role(RoleName=name), "NoSuchEntity")
                    _check_gone(lambda: iam.get_role(RoleName=name), "NoSuchEntity")
            else:
                resource = lm.get_function_configuration(FunctionName=name)
                if resource.get("Description") == marker:
                    _remove(lambda: lm.delete_function(FunctionName=name), "ResourceNotFoundException")
                    _check_gone(
                        lambda: lm.get_function_configuration(FunctionName=name),
                        "ResourceNotFoundException",
                    )
            return
        except Exception as exc:
            if getattr(exc, "response", {}).get("Error", {}).get("Code") not in (
                "ResourceNotFoundException",
                "NoSuchEntity",
            ):
                raise


@contextmanager
def temporary_worker(aws, path, take, jobs):
    """Deploy the just-built package and delete only resources created during this invocation."""
    with ZipFile(path) as archive:
        spec = json.loads(archive.read("fableframe/lambda_frames/take.json"))
    if spec != json.loads(json.dumps(configuration(take))):
        raise ValueError("The package does not match the take")
    preflight(aws, jobs)
    code = Path(path).read_bytes()
    name = "fableframe-" + secrets.token_hex(10)
    iam = aws["iam"]
    lm = aws["lambda"]
    print(f"Temporary worker and role: {name}", flush=True)
    marker = f"Temporary Fableframe worker {name}"
    try:
        role = iam.create_role(
            RoleName=name,
            AssumeRolePolicyDocument=TRUST,
            Description=marker,
        )["Role"]
    except BaseException as exc:
        # A dropped create response may still correspond to a real role.
        if not getattr(exc, "response", None):
            _recover(iam, lm, name, marker, role_only=True)
        raise
    try:
        # A CPU-only worker needs no calls to other services. In particular
        # it cannot create a log group or write to a bucket. Capture LogType=Tail.
        def create():
            return lm.create_function(
                FunctionName=name,
                Description=marker,
                Role=role["Arn"],
                Runtime="python3.12",
                Architectures=["x86_64"],
                Code={"ZipFile": code},
                Timeout=TIMEOUT,
                MemorySize=MEMORY,
                EphemeralStorage={"Size": 512},
                Handler="fableframe.lambda_frames.worker.handler",
                Publish=False,
                Environment={"Variables": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}},
            )

        try:
            info = _retry(create, ("InvalidParameterValueException",))
        except BaseException as exc:
            if not getattr(exc, "response", None):
                _recover(iam, lm, name, marker, role_only=False)
            raise
        try:
            if info["CodeSha256"] != base64.b64encode(sha256(code).digest()).decode():
                raise RuntimeError("Uploaded worker checksum does not match local package")
            lm.get_waiter("function_active_v2").wait(
                FunctionName=name, WaiterConfig={"Delay": 2, "MaxAttempts": 40}
            )
            state = lm.get_function_configuration(FunctionName=name)
            if (
                state["CodeSha256"] != info["CodeSha256"]
                or state["Timeout"] != TIMEOUT
                or state["MemorySize"] != MEMORY
                or state["Role"] != role["Arn"]
                or state["EphemeralStorage"]["Size"] != 512
            ):
                raise RuntimeError("Unexpected Lambda configuration")
            yield name
        finally:
            _remove(lambda: lm.delete_function(FunctionName=name), "ResourceNotFoundException")
            _check_gone(
                lambda: lm.get_function_configuration(FunctionName=name), "ResourceNotFoundException"
            )
    finally:
        _remove(lambda: iam.delete_role(RoleName=name), "NoSuchEntity")
        _check_gone(lambda: iam.get_role(RoleName=name), "NoSuchEntity")
    print("Verified removal of the temporary Lambda function and role", flush=True)
