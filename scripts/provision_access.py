"""Prepare a fresh local key set without displaying or accepting plaintext tokens."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.access import Principal,issue


def create(directory, users, operators):
    identities=[]
    for role, values in (("inference",users),("operator",operators)):
        for value in values:
            tenant,_,user=value.partition(":")
            identities.append(Principal(tenant,user,role))
    if len(set(identities))!=len(identities):
        raise ValueError("duplicate principal")
    directory.mkdir(mode=0o700)

    def write(name, contents):
        fd=os.open(directory/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w",encoding="utf8") as stream:
            stream.write(contents+"\n")

    records=[]
    for identity in identities:
        token,record=issue(identity)
        write(f"{identity.role}-{identity.tenant}:{identity.user}.key",token)
        records.append(record)
    write("access.json",json.dumps(records,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("users",nargs="+",metavar="TENANT:USER")
    parser.add_argument("--operator",action="append",default=[],metavar="TENANT:USER")
    args=parser.parse_args()
    try:
        create(args.directory,args.users,args.operator)
    except (ValueError,OSError) as error:
        parser.error(str(error))
