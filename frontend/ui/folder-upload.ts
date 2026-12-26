// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

export type RelativeFile = File & {
    _relativePath?: string;
    webkitRelativePath?: string;
};

interface WebkitFileSystemFileEntry {
    isFile: true;
    isDirectory: false;
    name: string;
    file(callback: (file: File) => void, errorCallback?: (error: unknown) => void): void;
}

interface WebkitFileSystemDirectoryEntry {
    isFile: false;
    isDirectory: true;
    name: string;
    createReader(): {
        readEntries(callback: (entries: WebkitFileSystemEntry[]) => void, errorCallback?: (error: unknown) => void): void;
    };
}

type WebkitFileSystemEntry = WebkitFileSystemFileEntry | WebkitFileSystemDirectoryEntry;

type DragItemWithHandles = DataTransferItem & {
    getAsFileSystemHandle?: () => Promise<FileSystemFileHandle | FileSystemDirectoryHandle | null>;
    webkitGetAsEntry?: () => WebkitFileSystemEntry | null;
};

interface DropDetectionResult {
    files: RelativeFile[];
    folderName: string | null;
}

export function withRelativePath(file: File, path: string): RelativeFile {
    const relativeFile = file as RelativeFile;
    relativeFile._relativePath = path;
    return relativeFile;
}

/** The File of an entry, or null when the browser cannot read it: one unreadable file must not hold back a drop. */
function readEntryFile(entry: WebkitFileSystemFileEntry): Promise<File | null> {
    return new Promise((resolve) => entry.file(resolve, () => resolve(null)));
}

async function traverseDirectory(entry: WebkitFileSystemEntry, basePath: string): Promise<RelativeFile[]> {
    const files: RelativeFile[] = [];
    if (entry.isFile) {
        const file = await readEntryFile(entry);
        if (file) files.push(withRelativePath(file, basePath ? `${basePath}/${file.name}` : file.name));
        return files;
    }
    if (entry.isDirectory) {
        const dirPath = basePath ? `${basePath}/${entry.name}` : entry.name;
        const entries = await readAllEntries(entry);
        for (let i = 0; i < entries.length; i++) {
            const childFiles = await traverseDirectory(entries[i], dirPath);
            files.push.apply(files, childFiles);
        }
    }
    return files;
}

function readAllEntries(dirEntry: WebkitFileSystemDirectoryEntry): Promise<WebkitFileSystemEntry[]> {
    return new Promise((resolve) => {
        const reader = dirEntry.createReader();
        const all: WebkitFileSystemEntry[] = [];
        function readBatch() {
            reader.readEntries((entries) => {
                if (entries.length === 0) {
                    resolve(all);
                } else {
                    all.push.apply(all, entries);
                    readBatch();
                }
            }, () => resolve(all)); // A folder that stops answering keeps what it already gave.
        }
        readBatch();
    });
}

async function traverseFileSystemDirectory(
    handle: FileSystemDirectoryHandle,
    basePath: string,
): Promise<RelativeFile[]> {
    const files: RelativeFile[] = [];
    for await (const entry of handle.entries()) {
        const name = entry[0];
        const child = entry[1];
        const childPath = `${basePath}/${name}`;
        if (child.kind === 'file') {
            const file = await child.getFile();
            files.push(withRelativePath(file, childPath));
        } else if (child.kind === 'directory') {
            const childFiles = await traverseFileSystemDirectory(child, childPath);
            files.push.apply(files, childFiles);
        }
    }
    return files;
}

interface CapturedDropItem {
    handlePromise: Promise<FileSystemFileHandle | FileSystemDirectoryHandle | null> | null;
    entry: WebkitFileSystemEntry | null;
    file: File | null;
}

/**
 * Detect if drop contains folders using progressive enhancement.
 * imageHandler(file) is called for image files that should go to composer thumbnails.
 * Returns {files: File[], folderName: string | null}
 */
export async function detectDropItems(
    items: DataTransferItemList,
    imageHandler?: (file: File) => void,
): Promise<DropDetectionResult> {
    const allFiles: RelativeFile[] = [];
    let folderName: string | null = null;

    // Browsers clear DataTransferItemList after the current event turn yields to a microtask.
    // Snapshot every item's handle promise, webkit entry, and plain File synchronously BEFORE
    // the first `await` so multi-file drops never lose items #2..N.
    const captured: CapturedDropItem[] = [];
    for (let i = 0; i < items.length; i++) {
        const item = items[i] as DragItemWithHandles;
        if (item.kind !== 'file') continue;

        let handlePromise: Promise<FileSystemFileHandle | FileSystemDirectoryHandle | null> | null = null;
        if (typeof item.getAsFileSystemHandle === 'function') {
            try {
                handlePromise = item.getAsFileSystemHandle();
                // Prevent unhandled rejections if a later fallback resolves before this settles.
                void handlePromise.catch(() => null);
            } catch (_) {
                handlePromise = null;
            }
        }

        let entry: WebkitFileSystemEntry | null = null;
        if (typeof item.webkitGetAsEntry === 'function') {
            try {
                entry = item.webkitGetAsEntry() as WebkitFileSystemEntry | null;
            } catch (_) {
                entry = null;
            }
        }

        let file: File | null = null;
        try {
            file = item.getAsFile();
        } catch (_) {
            file = null;
        }

        captured.push({handlePromise, entry, file});
    }

    for (const snapshot of captured) {
        // Tier 1: File System Access API
        if (snapshot.handlePromise !== null) {
            try {
                const handle = await snapshot.handlePromise;
                if (handle && handle.kind === 'directory') {
                    folderName = folderName || handle.name;
                    const dirFiles = await traverseFileSystemDirectory(handle, handle.name);
                    for (let j = dirFiles.length - 1; j >= 0; j--) {
                        if (dirFiles[j].type.startsWith('image/') && imageHandler) {
                            imageHandler(dirFiles[j]);
                            dirFiles.splice(j, 1);
                        }
                    }
                    allFiles.push.apply(allFiles, dirFiles);
                    continue;
                }
                if (handle && handle.kind === 'file') {
                    const f = withRelativePath(await handle.getFile(), handle.name);
                    if (f.type.startsWith('image/') && imageHandler) {
                        imageHandler(f);
                    } else {
                        allFiles.push(f);
                    }
                    continue;
                }
            } catch (_) { /* fall through */ }
        }

        // Tier 2: webkitGetAsEntry
        if (snapshot.entry !== null) {
            const entry = snapshot.entry;
            if (entry.isDirectory) {
                folderName = folderName || entry.name;
                const dirFiles2 = await traverseDirectory(entry, '');
                for (let j = dirFiles2.length - 1; j >= 0; j--) {
                    if (dirFiles2[j].type.startsWith('image/') && imageHandler) {
                        imageHandler(dirFiles2[j]);
                        dirFiles2.splice(j, 1);
                    }
                }
                allFiles.push.apply(allFiles, dirFiles2);
                continue;
            }
            if (entry.isFile) {
                const file2 = await readEntryFile(entry);
                if (!file2) continue;
                const f2 = withRelativePath(file2, file2.name);
                if (f2.type.startsWith('image/') && imageHandler) {
                    imageHandler(f2);
                } else {
                    allFiles.push(f2);
                }
                continue;
            }
        }

        // Tier 3: Plain file
        if (snapshot.file !== null) {
            const relativeFile = withRelativePath(snapshot.file, snapshot.file.name);
            if (snapshot.file.type.startsWith('image/') && imageHandler) {
                imageHandler(snapshot.file);
            } else {
                allFiles.push(relativeFile);
            }
        }
    }

    return {files: allFiles, folderName: folderName};
}
