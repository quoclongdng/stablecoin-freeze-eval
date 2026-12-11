"""Constants. topic0 = keccak256(event signature), computed locally (topic0.py), not copied from secondary sources."""
import os

DATA = os.environ.get("PAPER13_DATA", "data")
AWS = "s3://aws-public-blockchain/v1.0/eth"
SEED = 13

# Contracts (lowercase)
USDT = "0xdac17f958d2ee523a2206206994597c13d831ec7"
USDC = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"   # proxy
PYUSD = "0x6c3ea9036406852006290770bedfcaba0e23a0e8"  # proxy
TETHER_MSIG = "0xc6cde7c39eb2f0f0095f41570af89efc2c1ea828"
TOKENS = {USDT: "USDT", USDC: "USDC", PYUSD: "PYUSD"}
DECIMALS = {"USDT": 6, "USDC": 6, "PYUSD": 6}  # verify with decimals() via RPC (topic0.py --check)

SIGS = {
    "USDT": ["AddedBlackList(address)", "RemovedBlackList(address)", "DestroyedBlackFunds(address,uint256)"],
    "USDC": ["Blacklisted(address)", "UnBlacklisted(address)"],
    "PYUSD": ["FreezeAddress(address)", "UnfreezeAddress(address)", "FrozenAddressWiped(address)"],
    "MSIG": ["Submission(uint256)", "Confirmation(address,uint256)", "Execution(uint256)",
             "ExecutionFailure(uint256)", "Revocation(address,uint256)"],
    "ERC20": ["Transfer(address,address,uint256)"],
}
