// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
//
// Runs its arguments as a child process and exits with the child's status.
//
// launchd starts the backup to the external disk through this binary so that macOS privacy protection
// (TCC) attributes the backup's file access, which includes the removable volume, to it: Full Disk Access
// is granted to this one binary, not to /bin/bash, which would extend it to every shell script on the
// machine. A child (not exec) keeps this binary the responsible process for everything the backup spawns.
import Foundation

let args = CommandLine.arguments.dropFirst()
guard let tool = args.first else {
    FileHandle.standardError.write("usage: backup-launcher <program> [args...]\n".data(using: .utf8)!)
    exit(64)
}
let child = Process()
child.executableURL = URL(fileURLWithPath: tool)
child.arguments = Array(args.dropFirst())
do {
    try child.run()
} catch {
    FileHandle.standardError.write("backup-launcher: \(error)\n".data(using: .utf8)!)
    exit(127)
}
child.waitUntilExit()
exit(child.terminationStatus)
