Reference identity: AReaL PR #2055
base e52cf9d1d0f1a5ef3ea5882808ebedbca4be1962
head bc64d1bdfe1c6e3aed00da7e7b2a9c85d7857743
pr2055.patch is the complete public base-to-head diff (6 files), not the
historical r30 experimental patch. SHA256:
c9ff3eace1ee735ae07cfc3d443dd145f524e264e71e979f4aef4be02a7f5cf7
Apply with: bash solution/solve.sh /app/areal
The script verifies the patch checksum and the touched preimages from the
common colocation export. No Git history is needed in the candidate directory.
This solution directory must not be copied into the agent-visible image.
Do not mark this solution verified until the public two-B300 run succeeds.
