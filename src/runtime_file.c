// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* Guest file system: PS4 mount points mapped onto host directories.
 *   /app0, /hostapp  -> game package root (read-only by convention)
 *   /temp0, /download0, /data, and mounts added by SaveData -> user directory
 * Guest descriptors are small integers in our own table; stdio 0-2 pass through.
 * Paths containing ".." components are rejected rather than normalized. */
#define _GNU_SOURCE
#include "runtime.h"
#include "platform.h"
#include "../gpu/shim/bb_env.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#define ERR(n) ((int32_t)(UINT32_C(0x80020000)|(n)))
#define MAX_FILES 1024
#define MAX_MOUNTS 64 /* app0, 16 save data slots, 16 add-ons and the rest */

typedef struct { int64_t sec, nsec; } GuestTimespec;
typedef struct {
    uint32_t dev, ino;
    uint16_t mode, nlink;
    uint32_t uid, gid, rdev;
    GuestTimespec atime, mtime, ctime;
    int64_t size, blocks;
    uint32_t blksize, flags, gen;
    int32_t lspare;
    GuestTimespec birthtime;
} GuestStat;
_Static_assert(sizeof(GuestStat)==120,"FreeBSD stat layout");

typedef struct { char *names; size_t count, *offsets; unsigned char *types; } Listing;
/* commit: a save file opened for writing is written to a temporary copy (temp), which replaces
 * the file (commit) in one rename when closed: a crash or a kill mid-save leaves the old file. */
typedef struct {
    int used, host, dirty; Listing *dir; size_t position; char path[512]; char *commit, *temp;
    uint64_t trace_reads, trace_bytes; double trace_first, trace_last; /* BB_FILE_TRACE */
} File;
/* update: the game's update (patch) folder, whose files take the place of the game's (issue #397);
 * empty when the game is one folder. Directories are listed from both. */
typedef struct { char guest[64]; char host[512]; char update[512]; } Mount;
static File files[MAX_FILES];
static Mount mounts[MAX_MOUNTS];
static size_t mount_count, opens, reads, writes, missing;
static uint64_t bytes_read;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;

static int save_path(const char *p) { return p && !strncmp(p,"/savedata",9); }
static int temp_name(const char *name) {
    size_t n=strlen(name);
    return n>6 && !strcmp(name+n-6,".bbtmp");
}
/* Copies left by a crash (none of them open): removed when their directory is mounted. */
static void remove_stale_temps(const char *dir,int depth) {
    DIR *d=opendir(dir);
    if (!d) return;
    for (struct dirent *e; (e=readdir(d));) {
        if (e->d_name[0]=='.') continue;
        char path[1024];
        if ((size_t)snprintf(path,sizeof(path),"%s/%s",dir,e->d_name)>=sizeof(path)) continue;
        if (temp_name(e->d_name)) {
            int open_now=0;
            for (int i=3;i<MAX_FILES;++i) if (files[i].used && files[i].temp && !strcmp(files[i].temp,path)) open_now=1;
            if (!open_now && !unlink(path)) printf("Runtime: removed %s (a save interrupted earlier; the file it would have replaced is intact)\n",path);
        } else if (depth<4 && e->d_type==DT_DIR) remove_stale_temps(path,depth+1);
    }
    closedir(d);
}

int runtime_file_mount(const char *guest,const char *host) {
    pthread_mutex_lock(&lock);
    for (size_t i=0;i<mount_count;++i) if (!strcmp(mounts[i].guest,guest)) {
        snprintf(mounts[i].host,sizeof(mounts[i].host),"%s",host);
        mounts[i].update[0]=0;
        pthread_mutex_unlock(&lock); return 0;
    }
    if (mount_count==MAX_MOUNTS || strlen(guest)>=64 || strlen(host)>=512) { pthread_mutex_unlock(&lock); return -1; }
    snprintf(mounts[mount_count].guest,64,"%s",guest);
    snprintf(mounts[mount_count].host,512,"%s",host);
    mounts[mount_count].update[0]=0;
    ++mount_count;
    if (save_path(guest)) remove_stale_temps(host,0);
    pthread_mutex_unlock(&lock);
    return 0;
}
void runtime_file_unmount(const char *guest) {
    pthread_mutex_lock(&lock);
    for (size_t i=0;i<mount_count;++i) if (!strcmp(mounts[i].guest,guest)) {
        mounts[i]=mounts[--mount_count]; break;
    }
    pthread_mutex_unlock(&lock);
}
static char user_root[512]="user";
const char *runtime_file_user_dir(void) { return user_root; }
/* bbport: the character's save the game is using (userdata0000..userdata0009, one per character;
 * userdata0010 holds the system data): the last such file it opened. Loading a character reads
 * its file and the game then writes only that one. Kept per host folder, for the BBSC kit's
 * journal and its restore (gpu/shim/bbport_kit_restore). */
static pthread_mutex_t slot_lock=PTHREAD_MUTEX_INITIALIZER;
static int active_slot=-1;
static char active_dir[1024];
static void note_save_slot(const char *host) {
    const char *name=strrchr(host,'/');
    unsigned slot;
    char tail;
    if (!name || sscanf(name+1,"userdata%4u%c",&slot,&tail)!=1 || slot>9) return;
    pthread_mutex_lock(&slot_lock);
    active_slot=(int)slot;
    snprintf(active_dir,sizeof(active_dir),"%.*s",(int)(name-host),host);
    pthread_mutex_unlock(&slot_lock);
}
int runtime_savedata_active_slot(char *dir, size_t size) {
    pthread_mutex_lock(&slot_lock);
    const int slot=active_slot;
    if (dir && size) snprintf(dir,size,"%s",slot>=0 ? active_dir : "");
    pthread_mutex_unlock(&slot_lock);
    return slot;
}
/* The update folder: BB_UPDATE_DIR, or a folder beside the game's (CUSA03173-UPDATE, ...). */
static int find_update_dir(const char *app0,char *out,size_t size) {
    const char *env=bb_env("BB_UPDATE_DIR");
    struct stat s;
    if (env && *env) {
        if (strlen(env)>=size) {
            fprintf(stderr,"Runtime: BB_UPDATE_DIR is too long; the game's own files are used\n");
            return 0;
        }
        if (!stat(env,&s) && S_ISDIR(s.st_mode)) { snprintf(out,size,"%s",env); return 1; }
        fprintf(stderr,"Runtime: BB_UPDATE_DIR=%s is not a folder; the game's own files are used\n",env);
        return 0;
    }
    /* BB_GAME_DIR is the game the user chose; app0 may be run.py's mod overlay in out/. */
    const char *setting=bb_env("BB_GAME_DIR");
    const char *root=setting && *setting ? setting : app0;
    char game[512];
    snprintf(game,sizeof(game),"%s",root ? root : "");
    size_t n=strlen(game);
    while (n>1 && game[n-1]=='/') game[--n]=0;
    static const char *const suffixes[]={"-UPDATE","-update","-patch","-PATCH","-Patch"};
    for (size_t i=0;i<sizeof(suffixes)/sizeof(*suffixes);++i) {
        char candidate[600];
        if ((size_t)snprintf(candidate,sizeof(candidate),"%s%s",game,suffixes[i])>=sizeof(candidate)) continue;
        if (!stat(candidate,&s) && S_ISDIR(s.st_mode) && strlen(candidate)<size) { snprintf(out,size,"%s",candidate); return 1; }
    }
    return 0;
}
static void set_update(const char *guest,const char *update) {
    pthread_mutex_lock(&lock);
    for (size_t i=0;i<mount_count;++i) if (!strcmp(mounts[i].guest,guest)) {
        snprintf(mounts[i].update,sizeof(mounts[i].update),"%s",update);
        break;
    }
    pthread_mutex_unlock(&lock);
}
void runtime_file_configure(const char *app0,const char *user) {
    char path[600], update[512];
    snprintf(user_root,sizeof(user_root),"%s",user);
    runtime_file_mount("/app0",app0);
    runtime_file_mount("/hostapp",app0);
    if (find_update_dir(app0,update,sizeof(update))) {
        set_update("/app0",update);
        set_update("/hostapp",update);
        printf("Runtime: update overlay %s: its files take the place of the game's\n",update);
    }
    runtime_remote_configure(app0);
    const char *writable[]={"temp0","download0","data"};
    mkdir(user,0755);
    for (int i=0;i<3;++i) {
        snprintf(path,sizeof(path),"%s/%s",user,writable[i]);
        mkdir(path,0755);
        char guest[32]; snprintf(guest,sizeof(guest),"/%s",writable[i]);
        runtime_file_mount(guest,path);
    }
}
/* The update's copy of a guest path under `prefix`, or the game's when `update_exists` is 0.
 * Pure (no file system): the caller checks that the update's file exists. */
static int overlay_path(const char *guest,const char *prefix,const char *base,const char *update,
                        int update_exists,char *out,size_t size) {
    const size_t n=strlen(prefix);
    if (strncmp(guest,prefix,n) || (guest[n] && guest[n]!='/')) return ENOENT;
    const char *root=update_exists ? update : base;
    if ((size_t)snprintf(out,size,"%s%s",root,guest+n)>=size) return ENAMETOOLONG;
    return 0;
}
/* Both host paths of a guest path, for a directory listing: 0 when it is not under an overlay. */
static int overlay_paths(const char *guest,char *base,size_t base_size,char *update,size_t update_size) {
    int found=0;
    pthread_mutex_lock(&lock);
    for (size_t i=0;i<mount_count;++i) {
        const Mount *m=&mounts[i];
        if (!m->update[0]) continue;
        if (!overlay_path(guest,m->guest,m->host,m->update,0,base,base_size) &&
            !overlay_path(guest,m->guest,m->host,m->update,1,update,update_size)) { found=1; break; }
    }
    pthread_mutex_unlock(&lock);
    return found;
}
/* Resolve a guest path to a host path; returns 0 or a host errno. */
static int translate(const char *guest,char *out,size_t size) {
    if (!guest || !*guest) return ENOENT;
    char buffer[1024];
    if (guest[0]!='/') snprintf(buffer,sizeof(buffer),"/app0/%s",guest);
    else snprintf(buffer,sizeof(buffer),"%s",guest);
    for (const char *p=buffer;(p=strstr(p,".."));p+=2)
        if ((p==buffer || p[-1]=='/') && (p[2]==0 || p[2]=='/')) return EACCES;
    pthread_mutex_lock(&lock);
    size_t best=0; const Mount *m=NULL;
    for (size_t i=0;i<mount_count;++i) {
        size_t n=strlen(mounts[i].guest);
        if (!strncmp(buffer,mounts[i].guest,n) && (buffer[n]=='/' || !buffer[n]) && n>best) { best=n; m=&mounts[i]; }
    }
    int result=0;
    if (!m) result=ENOENT;
    else {
        char candidate[1024];
        if (m->update[0] && !overlay_path(buffer,m->guest,m->host,m->update,1,candidate,sizeof(candidate)) &&
            !access(candidate,F_OK)) {
            if ((size_t)snprintf(out,size,"%s",candidate)>=size) result=ENAMETOOLONG;
        } else if ((size_t)snprintf(out,size,"%s%s",m->host,buffer+best)>=size) result=ENAMETOOLONG;
    }
    pthread_mutex_unlock(&lock);
    if (result==ENOENT) fprintf(stderr,"Runtime: no mount for guest path %s\n",guest);
    /* BB_FILE_TRACE=1: every guest path the game opens, stats or checks (mods, missing files). */
    static int trace=-1;
    if (trace<0) { const char *t=bb_env("BB_FILE_TRACE"); trace=t && t[0]=='1'; }
    if (trace) printf("File trace: %s -> %s\n",guest,result ? "(no mount)" : out);
    return result;
}
/* The PS4's file system ignores case, and the game asks for lower-case names
 * (adhoc/font/dbgfont14h.ccm): files from mods or dumps made elsewhere keep their own case.
 * After a miss, the host path is matched component by component ignoring case; true when it was
 * corrected (same length: only case differs). Only on misses: no cost for found files. */
static int fix_case(char *path) {
    if (path[0]!='/') return 0;
    char out[1024]="", trial[1024], part[256];
    const char *p=path;
    while (*p) {
        while (*p=='/') ++p;
        if (!*p) break;
        const char *end=strchr(p,'/');
        size_t len=end ? (size_t)(end-p) : strlen(p);
        if (len>=sizeof(part)) return 0;
        memcpy(part,p,len); part[len]=0;
        if ((size_t)snprintf(trial,sizeof(trial),"%s/%s",out,part)>=sizeof(trial)) return 0;
        if (access(trial,F_OK)) {
            DIR *d=opendir(out[0] ? out : "/");
            if (!d) return 0;
            int found=0;
            for (struct dirent *e;(e=readdir(d));)
                if (!strcasecmp(e->d_name,part)) { snprintf(trial,sizeof(trial),"%s/%s",out,e->d_name); found=1; break; }
            closedir(d);
            if (!found) return 0;
        }
        memcpy(out,trial,strlen(trial)+1);
        p+=len;
    }
    if (!strcmp(out,path) || strlen(out)!=strlen(path)) return 0;
    memcpy(path,out,strlen(out)+1);
    return 1;
}
static int host_flags(int flags) {
    int r;
    switch (flags&3) { case 0: r=O_RDONLY; break; case 1: r=O_WRONLY; break; default: r=O_RDWR; }
    if (flags&0x4) r|=O_NONBLOCK;
    if (flags&0x8) r|=O_APPEND;
    if (flags&0x80) r|=O_SYNC;
    if (flags&0x200) r|=O_CREAT;
    if (flags&0x400) r|=O_TRUNC;
    if (flags&0x800) r|=O_EXCL;
    if (flags&0x20000) r|=O_DIRECTORY;
    return r|O_CLOEXEC;
}
static void free_listing(Listing *l) { if (l) { free(l->names); free(l->offsets); free(l->types); free(l); } }
static Listing *list_directory(const char *path) {
    DIR *d=opendir(path);
    if (!d) return NULL;
    Listing *l=calloc(1,sizeof(*l));
    size_t capacity=0,bytes=0,cap_names=0;
    struct dirent *e;
    while (l && (e=readdir(d))) {
        if (temp_name(e->d_name)) continue;
        size_t n=strlen(e->d_name)+1;
        if (l->count==capacity) {
            capacity=capacity ? capacity*2 : 64;
            l->offsets=realloc(l->offsets,capacity*sizeof(size_t));
            l->types=realloc(l->types,capacity);
        }
        if (bytes+n>cap_names) { cap_names=(bytes+n)*2; l->names=realloc(l->names,cap_names); }
        if (!l->offsets || !l->types || !l->names) { fputs("Out of memory listing directory\n",stderr); exit(1); }
        memcpy(l->names+bytes,e->d_name,n);
        l->offsets[l->count]=bytes;
        unsigned char type=e->d_type;
        if (type==DT_LNK || type==DT_UNKNOWN) {
            struct stat entry;
            if (!fstatat(dirfd(d),e->d_name,&entry,0))
                type=S_ISDIR(entry.st_mode) ? DT_DIR : S_ISREG(entry.st_mode) ? DT_REG : type;
        }
        l->types[l->count]=type==DT_DIR ? 4 : type==DT_REG ? 8 : type==DT_LNK ? 10 : 0;
        ++l->count; bytes+=n;
    }
    closedir(d);
    return l;
}
static int listing_find(const Listing *l,const char *name) {
    for (size_t i=0;i<l->count;++i)
        if (!strcasecmp(l->names+l->offsets[i],name)) return (int)i;
    return -1;
}
/* The update's files shadow the game's by name (case-insensitively, as the PS4's file system
 * does); the game keeps the files the update does not have. */
static Listing *merge_listings(Listing *update,Listing *base) {
    if (!update) return base;
    if (!base) return update;
    Listing *l=calloc(1,sizeof(*l));
    if (!l) { free_listing(base); return update; } /* the update's files only */
    const size_t capacity=update->count+base->count;
    size_t names=0;
    for (size_t i=0;i<update->count;++i) names+=strlen(update->names+update->offsets[i])+1;
    for (size_t i=0;i<base->count;++i) names+=strlen(base->names+base->offsets[i])+1;
    l->offsets=capacity ? malloc(capacity*sizeof(size_t)) : NULL;
    l->types=capacity ? malloc(capacity) : NULL;
    l->names=names ? malloc(names) : NULL;
    if ((capacity && (!l->offsets || !l->types)) || (names && !l->names)) {
        free_listing(l); free_listing(base); return update; /* the update's files only */
    }
    size_t bytes=0;
    const Listing *sources[2]={update,base};
    for (int s=0;s<2;++s) for (size_t i=0;i<sources[s]->count;++i) {
        const char *name=sources[s]->names+sources[s]->offsets[i];
        if (listing_find(l,name)>=0) continue;
        size_t n=strlen(name)+1;
        memcpy(l->names+bytes,name,n);
        l->offsets[l->count]=bytes;
        l->types[l->count]=sources[s]->types[i];
        ++l->count; bytes+=n;
    }
    free_listing(update); free_listing(base);
    return l;
}
/* A game directory: the update's entries first, then the game's own (merged). */
static Listing *game_listing(const char *guest,const char *path) {
    char normalized[1024], base[1024], update[1024];
    const char *absolute=guest;
    if (guest[0]!='/') {
        snprintf(normalized,sizeof(normalized),"/app0/%s",guest);
        absolute=normalized;
    }
    if (!overlay_paths(absolute,base,sizeof(base),update,sizeof(update))) return list_directory(path);
    Listing *merged=merge_listings(list_directory(update),list_directory(base));
    return merged ? merged : list_directory(path);
}
static void convert_stat(const struct stat *s,GuestStat *g) {
    memset(g,0,sizeof(*g));
    g->dev=(uint32_t)s->st_dev; g->ino=(uint32_t)s->st_ino;
    g->mode=(uint16_t)s->st_mode; g->nlink=(uint16_t)s->st_nlink;
    g->size=s->st_size; g->blocks=s->st_blocks; g->blksize=(uint32_t)s->st_blksize;
    g->atime=(GuestTimespec){s->st_atim.tv_sec,s->st_atim.tv_nsec};
    g->mtime=(GuestTimespec){s->st_mtim.tv_sec,s->st_mtim.tv_nsec};
    g->ctime=(GuestTimespec){s->st_ctim.tv_sec,s->st_ctim.tv_nsec};
    g->birthtime=g->ctime;
}
static File *get(int fd) {
    if (fd<3 || fd>=MAX_FILES || !files[fd].used) return NULL;
    return &files[fd];
}
/* BB_AUDIO_TRACE=1: sound file opens and failed reads (missing game sounds). */
/* BB_FILE_TRACE=1 (also on with BB_IMAGE_TRACE=1): game file opens and closes, with what was
 * read in between, on CLOCK_MONOTONIC seconds (the texture trace's clock, in either process). */
static int file_trace(void) {
    static int v=-1;
    if (v<0) { const char *e=bb_env("BB_FILE_TRACE"), *i=bb_env("BB_IMAGE_TRACE"); v=(e && e[0]=='1') || (i && i[0]=='1'); }
    return v;
}
static double trace_seconds(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    return (double)(ts.tv_sec%100000)+(double)ts.tv_nsec*1e-9;
}
static const char *trace_thread(char *out,size_t size) {
    out[0]=0;
#if defined(__APPLE__) || defined(__linux__)
    pthread_getname_np(pthread_self(),out,size);
#endif
    return out[0] ? out : "?";
}
static void trace_read(int fd,int64_t n) {
    if (!file_trace() || n<=0) return;
    pthread_mutex_lock(&lock);
    File *f=(fd>=3 && fd<MAX_FILES && files[fd].used) ? &files[fd] : NULL;
    if (f) {
        double t=trace_seconds();
        if (!f->trace_reads) f->trace_first=t;
        f->trace_last=t; ++f->trace_reads; f->trace_bytes+=(uint64_t)n;
    }
    pthread_mutex_unlock(&lock);
}
static int audio_trace(void) { static int v=-1; if (v<0) { const char *e=bb_env("BB_AUDIO_TRACE"); v=e && e[0]=='1'; } return v; }
/* BB_SAVE_TRACE=1: every operation on save files (/savedataN). */
static int save_trace(void) { static int v=-1; if (v<0) { const char *e=bb_env("BB_SAVE_TRACE"); v=e && e[0]=='1'; } return v; }
/* Game mounts (including linked mod overlays) are read-only. Saves use other mounts. */
static int game_path(const char *p) {
    if (!p || !*p) return 0;
    if (*p!='/') return 1;
    return (!strncmp(p,"/app0",5) && (!p[5] || p[5]=='/')) ||
           (!strncmp(p,"/hostapp",8) && (!p[8] || p[8]=='/'));
}
/* Saves (/savedataN): see File. The copy starts as the old file unless the open truncates. */
static unsigned temp_serial;
static int copy_contents(int from,int to) {
    char buffer[65536];
    for (;;) {
        ssize_t n=read(from,buffer,sizeof(buffer));
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return n<0 ? -1 : 0;
        for (ssize_t done=0; done<n;) {
            ssize_t w=write(to,buffer+done,(size_t)(n-done));
            if (w<0 && errno==EINTR) continue;
            if (w<0) return -1;
            done+=w;
        }
    }
}
/* A save file open for writing is its copy to the operations by path too (the game stats the
 * file it is writing, which may not exist yet: it renames the old one to its backup first). */
static void current_copy(char *path,size_t size,int write) {
    pthread_mutex_lock(&lock);
    for (int i=3;i<MAX_FILES;++i)
        if (files[i].used && files[i].commit && !strcmp(files[i].commit,path)) { snprintf(path,size,"%s",files[i].temp); files[i].dirty|=write; break; }
    pthread_mutex_unlock(&lock);
}
/* Returns the descriptor of the copy, or -(errno). */
static int open_for_commit(const char *path,const char *source,int flags,int mode,char **commit,char **temp) {
    int hf=host_flags(flags);
    struct stat s;
    int exists=!stat(source,&s);
    if (exists && !S_ISREG(s.st_mode)) { int h=open(path,hf,mode ? mode : 0644); return h<0 ? -errno : h; }
    if (exists && (hf&O_CREAT) && (hf&O_EXCL)) return -EEXIST;
    if (!exists && !(hf&O_CREAT)) return -ENOENT;
    size_t n=strlen(path)+32;
    char *t=malloc(n), *c=strdup(path);
    if (!t || !c) { free(t); free(c); return -ENOMEM; }
    snprintf(t,n,"%s.%u.bbtmp",path,__atomic_add_fetch(&temp_serial,1,__ATOMIC_RELAXED));
    int out=open(t,O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC,exists ? (int)(s.st_mode&07777) : mode ? mode : 0644);
    int e=out<0 ? errno : 0;
    if (!e && exists && !(hf&O_TRUNC)) {
        int in=open(source,O_RDONLY|O_CLOEXEC);
        if (in<0 || copy_contents(in,out)) e=errno ? errno : EIO;
        if (in>=0) close(in);
    }
    if (out>=0) close(out);
    int host=e ? -1 : open(t,hf&~(O_CREAT|O_EXCL|O_TRUNC));
    if (host<0) {
        if (!e) e=errno;
        unlink(t); free(t); free(c);
        return -e;
    }
    *commit=c; *temp=t;
    return host;
}
static void sync_directory(const char *file) {
    char dir[1024];
    snprintf(dir,sizeof(dir),"%s",file);
    char *slash=strrchr(dir,'/');
    if (!slash) return;
    *slash=0;
    int d=open(dir,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if (d>=0) { fsync(d); close(d); }
}
static int commit_file(const File *f) {
    if (!f->dirty) { close(f->host); unlink(f->temp); return 0; } /* opened for writing, not written */
    int e=fsync(f->host) ? errno : 0;
    close(f->host);
    if (!e && rename(f->temp,f->commit)) e=errno;
    if (e) {
        fprintf(stderr,"Runtime: save file %s not replaced (%s); the old one is kept\n",f->path,strerror(e));
        unlink(f->temp);
        return -e;
    }
    sync_directory(f->commit);
    return 0;
}
/* The game's option pages (menu/optionsetting.gfx, Scaleform): the ControllSetting layout
 * (sprite "_Option_ItemList_71", rows Item_0_0 .. Item_6_0) stacks its rows upwards, a later row
 * drawn over an earlier one, and a row's pop-up list showed the rows below it through. The port's
 * settings page (gpu/shim/bbport_game_menu.cpp) has pop-up rows there: the copy the game reads has
 * these rows' depths reversed, as the game's own LanguageSetting layout (made for pop-up rows)
 * has them. Only those depths change; anything unexpected in the file: the file as it is.
 * BB_GAME_MENU=0 (no port pages) leaves it alone too. */
typedef struct { const uint8_t *p; size_t bit; } Bits;
static unsigned bits_read(Bits *b,int n) {
    unsigned v=0;
    while (n--) { v=v<<1 | ((b->p[b->bit>>3]>>(7-(b->bit&7)))&1); ++b->bit; }
    return v;
}
/* A tag at `at` of `buf` (up to `end`): its code, body and the next tag. */
static int swf_tag(const uint8_t *buf,size_t at,size_t end,unsigned *code,size_t *body,size_t *len,size_t *next) {
    if (at+2>end) return 0;
    unsigned v=buf[at] | buf[at+1]<<8;
    *code=v>>6; *len=v&0x3f; *body=at+2;
    if (*len==0x3f) {
        if (at+6>end) return 0;
        *len=buf[at+2] | buf[at+3]<<8 | buf[at+4]<<16 | (size_t)buf[at+5]<<24;
        *body=at+6;
    }
    *next=*body+*len;
    return *next<=end;
}
/* The depth field of a placing or removing tag in a sprite, or NULL. */
static uint8_t *swf_depth(uint8_t *buf,unsigned code,size_t body,size_t len) {
    if ((code==26 || code==28) && len>=(code==26 ? 3u : 2u)) return buf+body+(code==26 ? 1 : 0);
    if (code==70 && len>=4) return buf+body+2;
    if (code==5 && len>=4) return buf+body+2;
    return NULL;
}
/* PlaceObject2/3's instance name ("Item_3_0"), or NULL. */
static const char *swf_place_name(const uint8_t *t,unsigned code,size_t len) {
    size_t p=code==70 ? 2 : 1;
    unsigned flags=t[0], flags2=code==70 ? t[1] : 0;
    p+=2;                                        /* depth */
    if (code==70 && (flags2&0x08)) { while (p<len && t[p]) ++p; ++p; } /* class name */
    if (flags&0x02) p+=2;                        /* character id */
    if (!(flags&0x20) || p>=len) return NULL;
    Bits b={t,p*8};
    if (flags&0x04) {                            /* matrix */
        if (bits_read(&b,1)) { int n=bits_read(&b,5); bits_read(&b,n); bits_read(&b,n); }
        if (bits_read(&b,1)) { int n=bits_read(&b,5); bits_read(&b,n); bits_read(&b,n); }
        int n=bits_read(&b,5); bits_read(&b,n); bits_read(&b,n);
        p=(b.bit+7)/8;
    }
    if (flags&0x08) {                            /* color transform with alpha */
        b.bit=p*8;
        int add=bits_read(&b,1), mult=bits_read(&b,1), n=bits_read(&b,4);
        if (mult) for (int i=0;i<4;++i) bits_read(&b,n);
        if (add) for (int i=0;i<4;++i) bits_read(&b,n);
        p=(b.bit+7)/8;
    }
    if (flags&0x10) p+=2;                        /* ratio */
    if (p>=len || !memchr(t+p,0,len-p)) return NULL;
    return (const char *)t+p;
}
/* Reverses the item rows' depths of the ControllSetting layout in `buf` (an uncompressed GFX). */
static int fix_option_layout(uint8_t *buf,size_t size) {
    if (size<16 || memcmp(buf,"GFX",3)) return 0;
    const size_t rect=(5+4*(buf[8]>>3)+7)/8, first=8+rect+4;
    static const char wanted[]="OptionSetting_fla._Option_ItemList_71";
    unsigned code; size_t body,len,next;
    long sprite=-1;
    for (size_t at=first; swf_tag(buf,at,size,&code,&body,&len,&next) && code; at=next) {
        if (code!=76 || len<2) continue;          /* SymbolClass: ids and class names */
        size_t p=body+2;
        for (unsigned i=0,n=buf[body] | buf[body+1]<<8; i<n && p+2<next; ++i) {
            unsigned id=buf[p] | buf[p+1]<<8;
            const char *name=(const char *)buf+p+2;
            if (!memchr(name,0,next-p-2)) return 0;
            if (!strcmp(name,wanted)) sprite=id;
            p+=2+strlen(name)+1;
        }
    }
    if (sprite<0) return 0;
    for (size_t at=first; swf_tag(buf,at,size,&code,&body,&len,&next) && code; at=next) {
        if (code!=39 || len<4 || (buf[body] | buf[body+1]<<8)!=sprite) continue;
        /* The items' depths as placed (frame 0), Item_0_0 .. Item_6_0. */
        unsigned depth[7]={0};
        size_t inner,ilen,inext;
        unsigned c;
        for (size_t t=body+4; swf_tag(buf,t,next,&c,&inner,&ilen,&inext) && c && c!=1; t=inext) {
            if (c!=26 && c!=70) continue;
            const char *name=swf_place_name(buf+inner,c,ilen);
            const uint8_t *d=swf_depth(buf,c,inner,ilen);
            if (name && d && !strncmp(name,"Item_",5) && name[5]>='0' && name[5]<='6' && !strcmp(name+6,"_0"))
                depth[name[5]-'0']=d[0] | d[1]<<8;
        }
        for (int i=0;i<7;++i) if (!depth[i] || (i && depth[i]<=depth[i-1])) return 0;
        for (size_t t=body+4; swf_tag(buf,t,next,&c,&inner,&ilen,&inext) && c; t=inext) {
            uint8_t *d=swf_depth(buf,c,inner,ilen);
            if (!d) continue;
            const unsigned v=d[0] | d[1]<<8;
            for (int i=0;i<7;++i) {
                if (v==depth[i]) { d[0]=depth[6-i]&0xff; d[1]=depth[6-i]>>8; break; }
            }
        }
        return 1;
    }
    return 0;
}
/* The host file for `guest`: a fixed copy (a memfd) for the option layouts, else `host`. */
static int menu_layout_file(const char *guest,int host) {
    static const char suffix[]="/menu/optionsetting.gfx";
    const size_t n=strlen(guest), k=sizeof(suffix)-1;
    if ((bb_env_off("BB_GAME_MENU")) || n<k || strcasecmp(guest+n-k,suffix)) return host;
    struct stat s;
    if (fstat(host,&s) || s.st_size<=0 || s.st_size>(16<<20)) return host;
    uint8_t *buf=malloc((size_t)s.st_size);
    if (!buf) return host;
    if (pread(host,buf,(size_t)s.st_size,0)!=s.st_size || !fix_option_layout(buf,(size_t)s.st_size)) {
        free(buf); return host;
    }
    int fixed=memfd_create("optionsetting.gfx",MFD_CLOEXEC);
    if (fixed<0 || write(fixed,buf,(size_t)s.st_size)!=s.st_size || lseek(fixed,0,SEEK_SET)) {
        if (fixed>=0) close(fixed);
        free(buf); return host;
    }
    free(buf);
    close(host);
    static int told;
    if (!__atomic_exchange_n(&told,1,__ATOMIC_RELAXED))
        printf("Runtime: %s: the settings rows stack downwards (pop-up lists cover the rows below)\n",guest);
    return fixed;
}
/* All operations return >=0 or -(host errno); wrappers adapt the convention. */
/* The host file a guest path opens (mods and case included), for the GPU side reading the game's
 * own files (gpu/: button prompt icons). 0 or a host errno. */
int runtime_file_host_path(const char *guest,char *out,size_t size) {
    const int e=translate(guest,out,size);
    if (e) return e;
    if (access(out,F_OK)!=0 && !fix_case(out)) return ENOENT;
    return runtime_remote_fetch(out);
}
/* The update's and the game's folders for a guest path: consumers that read several files of one
 * folder (trophies) look there in that order. 0, or ENOENT when there is no update (issue #397). */
int runtime_file_host_dirs(const char *guest,char *update,size_t update_size,char *base,size_t base_size) {
    char u[1024], b[1024];
    if (!overlay_paths(guest,b,sizeof(b),u,sizeof(u))) return ENOENT;
    if ((size_t)snprintf(update,update_size,"%s",u)>=update_size ||
        (size_t)snprintf(base,base_size,"%s",b)>=base_size) return ENAMETOOLONG;
    return 0;
}
static int64_t do_open(const char *guest,int flags,int mode) {
    if (game_path(guest) && (flags & (3|0x8|0x200|0x400|0x800))) return -EROFS;
    char path[1024];
    int e=translate(guest,path,sizeof(path));
    if (e) return -e;
    char *commit=NULL, *temp=NULL, current[1024];
    snprintf(current,sizeof(current),"%s",path);
    if (save_path(guest)) current_copy(current,sizeof(current),0);
    int host;
    if (save_path(guest) && (flags&3)) {
        host=open_for_commit(path,current,flags,mode,&commit,&temp);
        if (host<0) { errno=-host; host=-1; }
    } else {
        if (game_path(guest) && (e=runtime_remote_fetch(current))) return -e;
        host=open(current,host_flags(flags),mode ? mode : 0644);
        if (host<0 && errno==ENOENT && !(flags&0x200) && !save_path(guest) && fix_case(current)) {
            if (game_path(guest) && (e=runtime_remote_fetch(current))) return -e;
            host=open(current,host_flags(flags),mode ? mode : 0644);
            snprintf(path,sizeof(path),"%s",current); // the directory listing below uses it
        }
    }
    if (host>=0 && !(flags&3) && game_path(guest)) host=menu_layout_file(guest,host);
    if (host>=0 && save_path(guest)) note_save_slot(path);
    if (save_trace() && save_path(guest))
        printf("Save trace: open(%s, flags 0x%x) -> host %d%s%s\n",guest,flags,host,temp ? ", copy " : "",temp ? temp : "");
    if (host<0) {
        e=errno;
        if (e==ENOENT) {
            ++missing;
            if (file_trace()) printf("File trace: t=%.3f open %s -> not found\n",trace_seconds(),guest);
            else printf("Runtime: open(%s) -> not found\n",guest);
        }
        return -e;
    }
    struct stat s;
    Listing *dir=NULL;
    if (!fstat(host,&s) && S_ISDIR(s.st_mode)) dir=game_listing(guest,path);
    pthread_mutex_lock(&lock);
    int fd=-1;
    for (int i=3;i<MAX_FILES;++i) if (!files[i].used) { fd=i; break; }
    if (fd<0) {
        pthread_mutex_unlock(&lock); close(host); free_listing(dir);
        if (temp) unlink(temp);
        free(commit); free(temp); return -EMFILE;
    }
    files[fd]=(File){.used=1,.host=host,.dir=dir,.commit=commit,.temp=temp};
    snprintf(files[fd].path,sizeof(files[fd].path),"%s",guest);
    ++opens;
    pthread_mutex_unlock(&lock);
    if (file_trace() && !dir) {
        char thread[64];
        printf("File trace: t=%.3f open %s -> fd %d, %lld bytes (thread %s)\n",trace_seconds(),guest,fd,
               (long long)s.st_size,trace_thread(thread,sizeof(thread)));
    }
    if (audio_trace() && strstr(guest,"sound/")) printf("Audio trace: open(%s) -> fd %d, %lld bytes\n",guest,fd,(long long)s.st_size);
    const char *mod_trace=bb_env("BB_MOD_TRACE"), *mod_root=bb_env("BB_MODS_DIR");
    if (mod_trace && mod_trace[0]=='1' && mod_root) {
        char actual[PATH_MAX],root[PATH_MAX];
        static unsigned traced;
        if (realpath(path,actual) && realpath(mod_root,root)) {
            size_t n=strlen(root);
            if (!strncmp(actual,root,n) && actual[n]=='/' &&
                __atomic_fetch_add(&traced,1,__ATOMIC_RELAXED)<32)
                printf("Mods: open %s -> %s\n",guest,actual);
        }
    }
    if (save_trace() && save_path(guest)) printf("Save trace: open(%s) -> fd %d\n",guest,fd);
    return fd;
}
static int64_t do_close(int fd) {
    if (fd>=0 && fd<3) return 0;
    pthread_mutex_lock(&lock);
    File *f=get(fd);
    if (!f) { pthread_mutex_unlock(&lock); return -EBADF; }
    if (file_trace() && !f->dir)
        printf("File trace: t=%.3f close fd %d %s: %llu reads, %llu bytes, read from t=%.3f to t=%.3f\n",
               trace_seconds(),fd,f->path,(unsigned long long)f->trace_reads,(unsigned long long)f->trace_bytes,
               f->trace_first,f->trace_last);
    File closed=*f;
    *f=(File){0};
    pthread_mutex_unlock(&lock);
    free_listing(closed.dir);
    int result=0;
    if (closed.temp) result=commit_file(&closed);
    else close(closed.host);
    if (save_trace() && save_path(closed.path))
        printf("Save trace: close(fd %d, %s)%s -> %d\n",fd,closed.path,closed.temp ? closed.dirty ? " commit" : " unwritten" : "",result);
    free(closed.commit); free(closed.temp);
    return result;
}
static int host_fd(int fd) {
    if (fd>=0 && fd<3) return fd;
    File *f=get(fd);
    return f ? f->host : -1;
}
static int host_fd_written(int fd) {
    if (fd>=0 && fd<3) return fd;
    File *f=get(fd);
    if (!f) return -1;
    if (!f->dirty && save_trace() && save_path(f->path)) printf("Save trace: first write to fd %d (%s)\n",fd,f->path);
    f->dirty=1;
    return f->host;
}
/* The GPU side is told of the write first (runtime_memory_note_write: its tracking unprotects the
 * range). Pages protected again meanwhile would make the kernel's copy fail with EFAULT instead
 * of faulting to our handler: a user-mode write to each page first goes through the handler. */
static void touch_for_write(void *buffer,uint64_t size) {
    if (!size) return;
    uintptr_t p=(uintptr_t)buffer & ~(uintptr_t)4095, end=(uintptr_t)buffer+size;
    for (; p<end; p+=4096) {
        volatile unsigned char *b=(volatile unsigned char *)(p<(uintptr_t)buffer ? (uintptr_t)buffer : p);
        *b=*b;
    }
}
/* A page protected again between the touch and the kernel's copy (the GPU side re-arms its write
 * traps): EFAULT with nothing read. Touched again, the read is tried again a few times. */
static ssize_t read_retrying(int h,void *buffer,uint64_t size,int64_t offset,int positional) {
    ssize_t n=-1;
    for (int attempt=0; attempt<8; ++attempt) {
        n=positional ? pread(h,buffer,size,offset) : read(h,buffer,size);
        if (n>=0 || errno!=EFAULT) break;
        touch_for_write(buffer,size);
    }
    return n;
}
static int64_t do_read(int fd,void *buffer,uint64_t size) {
    int h=host_fd(fd);
    if (h<0) return -EBADF;
    runtime_memory_note_write((uintptr_t)buffer,size);
    /* Write traps over the buffer lifted at once (one call), not page by page through the fault
     * handler: a level's files streaming in made 12-15 thousand faults a second (Windows: hitches
     * of 60-200 ms, its exceptions cost more). */
    runtime_memory_prepare_cpu_write((uintptr_t)buffer,size);
    touch_for_write(buffer,size);
    ssize_t n=read_retrying(h,buffer,size,0,0);
    if (n<0) { if (audio_trace()) printf("Audio trace: read(fd %d, %llu) failed, errno %d\n",fd,(unsigned long long)size,errno); return -errno; }
    if (n>0) runtime_memory_note_write((uintptr_t)buffer,(uint64_t)n); /* and once the data is there */
    if (n>0) runtime_memory_note_cpu_write((uintptr_t)buffer,(uint64_t)n);
    __atomic_add_fetch(&reads,1,__ATOMIC_RELAXED); __atomic_add_fetch(&bytes_read,(uint64_t)n,__ATOMIC_RELAXED);
    trace_read(fd,n);
    return n;
}
static int64_t do_pread(int fd,void *buffer,uint64_t size,int64_t offset) {
    int h=host_fd(fd);
    if (h<0) return -EBADF;
    runtime_memory_note_write((uintptr_t)buffer,size);
    /* Write traps over the buffer lifted at once (one call), not page by page through the fault
     * handler: a level's files streaming in made 12-15 thousand faults a second (Windows: hitches
     * of 60-200 ms, its exceptions cost more). */
    runtime_memory_prepare_cpu_write((uintptr_t)buffer,size);
    touch_for_write(buffer,size);
    ssize_t n=read_retrying(h,buffer,size,offset,1);
    if (n<0) { if (audio_trace()) printf("Audio trace: pread(fd %d, %llu @%lld) failed, errno %d\n",fd,(unsigned long long)size,(long long)offset,errno); return -errno; }
    if (n>0) runtime_memory_note_write((uintptr_t)buffer,(uint64_t)n); /* and once the data is there */
    if (n>0) runtime_memory_note_cpu_write((uintptr_t)buffer,(uint64_t)n);
    __atomic_add_fetch(&reads,1,__ATOMIC_RELAXED); __atomic_add_fetch(&bytes_read,(uint64_t)n,__ATOMIC_RELAXED);
    trace_read(fd,n);
    return n;
}
/* Pages the GPU side keeps without access (data newer in VRAM, runtime_memory_trap reasons from
 * 16 up) would make the kernel's copy fail with EFAULT: a user-mode read of each page first goes
 * through the handler, which copies the data back. */
static void touch_for_read(const void *buffer,uint64_t size) {
    if (!size) return;
    uintptr_t p=(uintptr_t)buffer & ~(uintptr_t)4095, end=(uintptr_t)buffer+size;
    for (; p<end; p+=4096)
        (void)*(volatile const unsigned char *)(p<(uintptr_t)buffer ? (uintptr_t)buffer : p);
}
static int64_t do_write(int fd,const void *buffer,uint64_t size) {
    int h=host_fd_written(fd);
    if (h<0) return -EBADF;
    touch_for_read(buffer,size);
    ssize_t n=write(h,buffer,size);
    if (n<0) return -errno;
    __atomic_add_fetch(&writes,1,__ATOMIC_RELAXED);
    return n;
}
static int64_t do_pwrite(int fd,const void *buffer,uint64_t size,int64_t offset) {
    int h=host_fd_written(fd);
    if (h<0) return -EBADF;
    touch_for_read(buffer,size);
    ssize_t n=pwrite(h,buffer,size,offset);
    return n<0 ? -errno : n;
}
static int64_t do_lseek(int fd,int64_t offset,int whence) {
    if (save_trace()) { File *t=get(fd); if (t && save_path(t->path)) printf("Save trace: lseek(fd %d, %lld, %d)\n",fd,(long long)offset,whence); }
    File *f=get(fd);
    if (!f) return -EBADF;
    if (whence<0 || whence>2) return -EINVAL;
    if (f->dir) {
        /* Directory offsets are entry indices for getdirentries. */
        if (whence==0 && offset>=0) { f->position=(size_t)offset; return offset; }
        return -EINVAL;
    }
    off_t r=lseek(f->host,offset,whence);
    return r<0 ? -errno : r;
}
static int64_t do_fstat(int fd,GuestStat *out) {
    if (save_trace()) { File *t=get(fd); if (t && save_path(t->path)) printf("Save trace: fstat(fd %d)\n",fd); }
    int h=host_fd(fd);
    if (h<0) return -EBADF;
    if (!out) return -EFAULT;
    struct stat s;
    if (fstat(h,&s)) return -errno;
    convert_stat(&s,out); return 0;
}
static int64_t do_stat(const char *guest,GuestStat *out) {
    char path[1024]; struct stat s;
    int e=translate(guest,path,sizeof(path));
    if (e) return -e;
    if (save_path(guest)) current_copy(path,sizeof(path),0);
    if (!out) return -EFAULT;
    int r=stat(path,&s) ? -errno : 0;
    if (r==-ENOENT && !save_path(guest) && fix_case(path)) r=stat(path,&s) ? -errno : 0;
    if (save_trace() && save_path(guest)) printf("Save trace: stat(%s) -> %d, %lld bytes\n",guest,r,r ? -1LL : (long long)s.st_size);
    if (r) return r;
    convert_stat(&s,out);
    int64_t size;
    if (game_path(guest) && runtime_remote_size(path,&size)) out->size=size; /* not fetched yet */
    return 0;
}
static int64_t do_getdents(int fd,char *buffer,uint64_t size,int64_t *basep) {
    pthread_mutex_lock(&lock);
    File *f=get(fd);
    int64_t result=0;
    if (!f) result=-EBADF;
    else if (!f->dir) result=-EINVAL;
    else if (!buffer) result=-EFAULT;
    else if (size<512) result=-EINVAL;
    else {
        if (basep) *basep=(int64_t)f->position;
        uint64_t written=0;
        while (f->position<f->dir->count) {
            const char *name=f->dir->names+f->dir->offsets[f->position];
            size_t n=strlen(name); if (n>255) n=255;
            uint16_t reclen=(uint16_t)((8+n+1+7)&~(size_t)7);
            if (written+reclen>size) break;
            char *p=buffer+written;
            memset(p,0,reclen);
            uint32_t ino=(uint32_t)f->position+1;
            memcpy(p,&ino,4); memcpy(p+4,&reclen,2);
            p[6]=(char)f->dir->types[f->position]; p[7]=(char)n;
            memcpy(p+8,name,n);
            written+=reclen; ++f->position;
        }
        result=(int64_t)written;
    }
    pthread_mutex_unlock(&lock);
    return result;
}
static int64_t path_op(const char *guest,int op,int mode) {
    if (game_path(guest)) return -EROFS;
    char path[1024];
    int e=translate(guest,path,sizeof(path));
    if (e) return -e;
    int r= op==0 ? mkdir(path,mode ? mode : 0755) : op==1 ? rmdir(path) : unlink(path);
    r=r ? -errno : 0;
    if (save_trace() && save_path(guest)) printf("Save trace: %s(%s) -> %d\n",op==0 ? "mkdir" : op==1 ? "rmdir" : "unlink",guest,r);
    return r;
}
static int64_t do_rename(const char *from,const char *to) {
    if (game_path(from) || game_path(to)) return -EROFS;
    char a[1024],b[1024];
    int e=translate(from,a,sizeof(a));
    if (!e) e=translate(to,b,sizeof(b));
    if (e) return -e;
    int r=rename(a,b) ? -errno : 0;
    if (save_trace() && (save_path(from) || save_path(to))) printf("Save trace: rename(%s, %s) -> %d\n",from,to,r);
    return r;
}
static int64_t do_ftruncate(int fd,int64_t length) {
    int h=host_fd_written(fd);
    if (h<0) return -EBADF;
    return ftruncate(h,length) ? -errno : 0;
}
static int64_t do_truncate(const char *guest,int64_t length) {
    if (game_path(guest)) return -EROFS;
    char path[1024];
    int e=translate(guest,path,sizeof(path));
    if (e) return -e;
    if (save_path(guest)) current_copy(path,sizeof(path),1);
    if (save_trace() && save_path(guest)) printf("Save trace: truncate(%s, %lld)\n",guest,(long long)length);
    return truncate(path,length) ? -errno : 0;
}
static int64_t do_fsync(int fd) { int h=host_fd(fd); if (h<0) return -EBADF; return fsync(h) ? -errno : 0; }
static int64_t do_access(const char *guest,int mode) {
    char path[1024];
    int e=translate(guest,path,sizeof(path));
    if (e) return -e;
    if (save_path(guest)) current_copy(path,sizeof(path),0);
    int r=access(path,mode&7) ? -errno : 0;
    if (r==-ENOENT && !save_path(guest) && fix_case(path)) r=access(path,mode&7) ? -errno : 0;
    return r;
}

/* Convention adapters: sceKernel* -> Orbis error codes, POSIX -> -1 + errno. */
static int64_t sce(int64_t r) { return r<0 ? ERR(runtime_guest_errno((int)-r)) : r; }
static int64_t posix(int64_t r) { if (r<0) { *runtime_errno()=runtime_guest_errno((int)-r); return -1; } return r; }
#define PAIR(name,params,args) \
    static ABI int64_t sce_##name params { return sce(do_##name args); } \
    static ABI int64_t posix_##name params { return posix(do_##name args); }
PAIR(open,(const char *p,int f,int m),(p,f,m))
PAIR(close,(int fd),(fd))
PAIR(read,(int fd,void *b,uint64_t n),(fd,b,n))
PAIR(pread,(int fd,void *b,uint64_t n,int64_t o),(fd,b,n,o))
PAIR(write,(int fd,const void *b,uint64_t n),(fd,b,n))
PAIR(pwrite,(int fd,const void *b,uint64_t n,int64_t o),(fd,b,n,o))
PAIR(lseek,(int fd,int64_t o,int w),(fd,o,w))
PAIR(fstat,(int fd,GuestStat *s),(fd,s))
PAIR(stat,(const char *p,GuestStat *s),(p,s))
PAIR(getdents,(int fd,char *b,uint64_t n,int64_t *base),(fd,b,n,base))
PAIR(rename,(const char *a,const char *b),(a,b))
PAIR(ftruncate,(int fd,int64_t l),(fd,l))
PAIR(truncate,(const char *p,int64_t l),(p,l))
PAIR(fsync,(int fd),(fd))
static ABI int64_t posix_access(const char *p,int m) { return posix(do_access(p,m)); }
static ABI int64_t sce_mkdir(const char *p,int m) { return sce(path_op(p,0,m)); }
static ABI int64_t posix_mkdir(const char *p,int m) { return posix(path_op(p,0,m)); }
static ABI int64_t sce_rmdir(const char *p) { return sce(path_op(p,1,0)); }
static ABI int64_t posix_rmdir(const char *p) { return posix(path_op(p,1,0)); }
static ABI int64_t sce_unlink(const char *p) { return sce(path_op(p,2,0)); }
static ABI int64_t posix_unlink(const char *p) { return posix(path_op(p,2,0)); }
static ABI int32_t sce_check_reachability(const char *p) {
    GuestStat s; return (int32_t)sce(do_stat(p,&s));
}

static const RuntimeExport exports[]={
    {"sceKernelOpen",sce_open}, {"open",posix_open}, {"_open",posix_open},
    {"sceKernelClose",sce_close}, {"close",posix_close}, {"_close",posix_close},
    {"sceKernelRead",sce_read}, {"read",posix_read}, {"_read",posix_read},
    {"sceKernelPread",sce_pread}, {"pread",posix_pread},
    {"sceKernelWrite",sce_write}, {"write",posix_write}, {"_write",posix_write},
    {"sceKernelPwrite",sce_pwrite}, {"pwrite",posix_pwrite},
    {"sceKernelLseek",sce_lseek}, {"lseek",posix_lseek},
    {"sceKernelFstat",sce_fstat}, {"fstat",posix_fstat},
    {"sceKernelStat",sce_stat}, {"stat",posix_stat},
    {"sceKernelGetdirentries",sce_getdents}, {"getdirentries",posix_getdents},
    {"sceKernelRename",sce_rename}, {"rename",posix_rename},
    {"sceKernelFtruncate",sce_ftruncate}, {"ftruncate",posix_ftruncate},
    {"sceKernelTruncate",sce_truncate}, {"truncate",posix_truncate},
    {"sceKernelFsync",sce_fsync}, {"fsync",posix_fsync},
    {"access",posix_access}, {"sceKernelCheckReachability",sce_check_reachability},
    {"sceKernelMkdir",sce_mkdir}, {"mkdir",posix_mkdir},
    {"sceKernelRmdir",sce_rmdir}, {"rmdir",posix_rmdir},
    {"sceKernelUnlink",sce_unlink}, {"unlink",posix_unlink},
};
uintptr_t runtime_file_resolve(const char *name) { return RUNTIME_LOOKUP(exports,name); }
/* Host-side helpers for other modules (e.g. SaveData, Fios). */
int64_t runtime_file_open(const char *p,int f,int m) { return do_open(p,f,m); }
int64_t runtime_file_close(int fd) { return do_close(fd); }
int64_t runtime_file_read(int fd,void *b,uint64_t n) { return do_read(fd,b,n); }
int64_t runtime_file_pread(int fd,void *b,uint64_t n,int64_t o) { return do_pread(fd,b,n,o); }
int64_t runtime_file_write(int fd,const void *b,uint64_t n) { return do_write(fd,b,n); }
int64_t runtime_file_lseek(int fd,int64_t o,int w) { return do_lseek(fd,o,w); }
int64_t runtime_file_stat(const char *p,void *s) { return do_stat(p,s); }
int64_t runtime_file_fstat(int fd,void *s) { return do_fstat(fd,s); }
int64_t runtime_file_getdents(int fd,char *b,uint64_t n,int64_t *base) { return do_getdents(fd,b,n,base); }
int runtime_file_translate(const char *guest,char *out,size_t size) {
    const int e=translate(guest,out,size);
    return e || !game_path(guest) ? e : runtime_remote_fetch(out); /* avplayer: the movie is read from the host */
}
void runtime_file_report(void) {
    printf("Runtime: files opened=%zu, reads=%zu (%llu bytes), writes=%zu, not found=%zu\n",
           opens,reads,(unsigned long long)bytes_read,writes,missing);
}
